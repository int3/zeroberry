# ZeroBerry — Technical audit and H100 investment recommendation

## Executive verdict

**ZeroBerry has demonstrated a genuinely effective learning algorithm. It has not yet demonstrated a scaling law.**

The distinction matters because the H100 runbook implicitly assumes the latter.

Going from Greedy's 33.20% to 53.16% against Classic HastyBot with a 1.78M-parameter network, no conventional leave tables, and single-pass inference is a substantial result. The most impressive part is that the network has learned enough strategy to improve itself through a neural simulation operator.

My biggest concern is that you're about to spend substantially more compute reproducing the systematic errors of that operator.

### My forecast

These are engineering forecasts conditional on successful execution, not statistical confidence intervals.

| System | Expected WR vs Classic HastyBot | Approx. Elo vs HastyBot |
|---|---:|---:|
| Current Gen 2, held-out | 53.16% | +22 |
| Current Gen 2 leave-preserving, VAL | 53.39% | +24 |
| H100 runbook unchanged, disappointing outcome | 53.5–54.5% | +24–31 |
| **H100 runbook unchanged, central forecast** | **54.5–55.5%** | **+31–38** |
| H100 runbook unchanged, excellent outcome | 56–57% | +42–49 |
| macondo-tf benchmark, as supplied | 57.65–58.42% | +54–59 |
| Improved zero-prior architecture and teacher, longer-term target | 57–60% | +49–70 |

I'm using the conventional logistic conversion:

\[
\Delta Elo=400\log_{10}\frac{p}{1-p}.
\]

These are opponent-relative Elo equivalents. They do not establish transitive head-to-head strength.

My subjective probabilities for the **unchanged H100 sprint**, assuming the infrastructure works and you finish three generations:

| Outcome | Probability |
|---|---:|
| Exceed 54% | 85–90% |
| Exceed 55% | 45–60% |
| Exceed 56% | 15–25% |
| Exceed 57% | 5–10% |
| Exceed 58.42% | <5% |

I would budget the sprint around **55%**, consider 56% an excellent result, and remove 60% from the runbook's realistic expectations.

**Can strictly zero-prior ZeroBerry beat macondo-tf?** Yes, realistically. I think the strongest route involves architectural changes and a better improvement operator.

**Can it beat Scribblez?** Conceivably, with a substantially more complete system. I would bet against the current single-pass architecture in a match against a strong search-enabled Scribblez configuration.

I reviewed the supplied snapshot directly. No shell commands were run. I take the competitor descriptions and benchmark figures as supplied. The missing `policy.py`, full evaluator, underlying MAGPIE implementation, and portions of the C wrapper limit what can be verified. I distinguish confirmed code issues from hypotheses below.

---

# 1. Results audit

## 1.1 The progression is real, but the causal attribution is too confident

| Milestone | TEST WR | Spread | Elo | Incremental Elo |
|---|---:|---:|---:|---:|
| Greedy | 33.20% | −41.32 | −121.5 | — |
| Rung 1 | 47.86% | −6.26 | −14.9 | +106.6 |
| Rung 2a | 49.40% | −1.34 | −4.2 | +10.7 |
| Rung 3 Gen 1 | 52.64% | +5.04 | +18.4 | +22.5 |
| Rung 3 Gen 2 | 53.16% | +6.56 | +22.0 | +3.6 |

Three conclusions are well supported.

1. **The original representation is remarkably efficient at learning basic equity.** Rung 1 recovered most of the approximately 121 Elo separating Greedy and HastyBot.
2. **Multi-move CRN distillation is the most consequential algorithmic improvement since the original Q-network.**
3. **A second generation improves the first.** The direct 50.91% ± 0.51% result against Gen 1 is convincing.

The fourth conclusion in `notes/h100-scaling-readiness.md`, that this improvement will continue compounding cleanly through another three or four generations, remains speculative.

You have observed **one successful transition between CRN-trained generations**.

Moreover, that transition changed several variables simultaneously:

- 100k → 120k labeled states.
- A stronger actor.
- A stronger bootstrap evaluator.
- Fresh positions.
- Additional optimization from a warm start.
- Four-ply extensions for `bag <= 7`.

There is no experiment isolating the contribution of teacher strength from extra training or depth.

### The cleanest missing control

Train another Gen 1 continuation using fresh states labeled by the original R2b teacher, matching Gen 2's training budget and depth.

Compare it against the actual Gen 2.

That tells you how much gain comes from policy iteration itself. Currently the +0.52 pp TEST improvement is evidence for the entire recipe.

## 1.2 Leave preservation is promising, still unproven

The actual ledger comparison is:

| Metric | Uniform Gen 2 | Leave-preserving Gen 2 | Difference |
|---|---:|---:|---:|
| VAL Hasty WR | 52.9825% | 53.3900% | +0.4075 pp |
| VAL Hasty spread | +5.6482 | +6.3706 | +0.7224 |
| VAL Greedy WR | 69.8900% | 70.1875% | +0.2975 pp |
| Direct H2H | — | 50.1375% ± 0.4926% | +0.1375 pp |
| Direct H2H spread | — | +0.48 ± 0.78 | +0.48 |

The H2H WR confidence interval is approximately **49.64–50.63%**.

The result is compatible with a modest improvement, no effect, or a small regression.

The evaluation differences against Greedy and Hasty are correlated evidence. They share a trained model and potentially correlated evaluation seeds. They shouldn't be interpreted as three independent positive replications.

I would retain leave preservation as the provisional default because its mechanism is sensible and its measured compute penalty is small. I would remove the claim that this decision is settled.

## 1.3 The teacher ceiling has barely been measured

This is the single biggest experimental weakness.

| Teacher | Observed WR | Approximate 95% interval |
|---|---:|---:|
| CRN(R2b), 150 pairs | 58.67% | 53.97–63.37% |
| CRN(R3-G1), 150 pairs | 55.67% | 51.08–60.26% |

These intervals admit radically different interpretations.

The stronger underlying network apparently produced a weaker online teacher by three percentage points. The uncertainty is large enough that I wouldn't draw any conclusion from that reversal.

More importantly, the two teacher measurements you cite use:

```python
K = 4
R = 32
```

The H100 training plan uses:

```python
K = 8
R = 16
endgame_4ply_bag_thresh = 10
preserve_opp_leave = True
```

Those are materially different operators.

As we'll see below, `K=4` can mean only **two guaranteed neural candidates**.

You don't currently know whether the deployable equivalent of the H100 teacher is a 55%, 58%, or 60% player.

You also don't know whether its errors are primarily attributable to candidate recall, sampling variance, insufficient search depth, bootstrap bias, or opponent-rack modeling.

### Measurement budget

Extrapolating from ±4.59 pp at 150 pairs:

| Paired seeds | Approx. WR CI half-width |
|---:|---:|
| 150 | ±4.59 pp |
| 300 | ±3.25 pp |
| 1,000 | ±1.78 pp |
| 2,000 | ±1.26 pp |
| 5,000 | ±0.80 pp |
| 10,000 | ±0.56 pp |

The runbook's proposed 150–300-pair monitoring cannot reliably distinguish a 55% teacher from a 58% teacher.

I would spend some meaningful H100 time measuring the operator before using it to create six million training states.

---

# 2. `ZeroBerryQNet` audit

## 2.1 What I would absolutely keep

The basic decomposition is excellent.

```text
225 square tokens
 27 tile-type tokens
  1 global token
       ↓
Shared Transformer
       ↓
Projected square and tile representations
       ↓
Independent, inexpensive legal-action scoring
```

The following design choices are particularly good:

- Encoding the board once across all legal moves.
- Representing unseen counts explicitly.
- Giving each tile type a contextual representation.
- Using engine-derived cross-check sets and scores.
- Factoring the first Q-head linear layer.
- Maintaining a direct residual path for known immediate score.
- Using FP32 for final predictions under mixed precision.
- Using main-diagonal symmetry.
- Avoiding dependence on candidate ordering.

The model's inputs are largely appropriate for a zero-strategy-prior system. Cross-checks, legal scores, tile counts, premium squares, and leave counts are consequences of the rules.

The core architecture deserves to survive as your fast proposal network even if you eventually replace its final decision mechanism.

## 2.2 Biggest architectural weakness — the square-letter interaction

Look closely at `_score_moves_chunk_with_h32`:

```python
gathered = sq_q[env_idx.unsqueeze(1), sq_idx]
sq_comb = (
    gathered
    + self.placed_tile_emb(t_long)
    + self.placed_blank_emb(tb_long)
)

sq_mean = (sq_comb * valid_f).sum(dim=1) / denom
sq_max = sq_masked.max(dim=1).values * has_any
```

This is much more limiting than it looks.

For the mean branch,

\[
\frac1n\sum_i(h_{s_i}+e_{\ell_i}+b_i)
=
\frac1n\sum_i h_{s_i}
+
\frac1n\sum_i e_{\ell_i}
+
\frac1n\sum_i b_i.
\]

**The mean representation completely loses the assignment of letters to squares.**

Two plays covering the same squares with the same multiset of tiles, but different letter placements, have identical `sq_mean`.

The max branch can distinguish them. It is the only explicit pooled interaction between the square representation and newly placed letter before the downstream MLP.

The immediate score may also distinguish them, but it doesn't describe future board consequences.

This matters whenever the value of placing a letter depends on its precise relationship with existing words and future legal placements.

Examples include:

- Whether a particular new letter permits a high-scoring extension.
- Which letter opens a parallel play.
- The future accessibility of premium squares.
- Whether a newly created cross-word admits a particular reply.
- Whether a blank is committed to the strategically important square.

The trunk has substantial representational power, but it runs **before** learning which move is under consideration.

### Cheap fix

Insert a learned multiplicative interaction before pooling:

```python
tile_h = self.placed_tile_emb(t_long)
blank_h = self.placed_blank_emb(tb_long)

sq_comb = gathered + tile_h + blank_h

interaction = (
    self.sq_interaction_proj(gathered)
    * self.tile_interaction_proj(tile_h + blank_h)
)

sq_comb = sq_comb + self.interaction_out(interaction)
```

Use a low interaction dimension, perhaps 16–32, and zero-initialize the final projection for an exact warm start.

An even cheaper first experiment:

```python
sq_comb = gathered + tile_h + blank_h + alpha * gathered * tile_h
```

Initialize the learnable `alpha` at zero.

This preserves legal-move permutation equivariance and encode-once inference.

**I would test this before increasing the trunk to 14M parameters.**

The perimeter ablation doesn't answer this question. It repeats substantially the same additive pooling mechanism over additional squares.

## 2.3 The current perimeter ablation was structurally weak

`use_move_perimeter` adds:

```python
p_comb = (
    sq_perim[env_idx.unsqueeze(1), p_idx]
    + self.perim_tile_emb(p_tiles)
)
```

It has four limitations:

1. It pools pre-move representations.
2. It uses administrative geometric proximity instead of recomputing resulting legal constraints.
3. It repeats the additive square-letter pooling limitation.
4. It doesn't explicitly distinguish all relationships between the neighboring square and the placed tile.

Most importantly, **an adjacent empty square is not equivalent to a changed cross-check square**.

An extension can change legal constraints beyond an existing contiguous sequence of occupied squares. A local perimeter gather does not necessarily capture that relationship.

The experiment establishes that this particular implementation is poor value at 1.85× inference cost. It doesn't establish that the trunk already understands post-move board geometry.

I would reject the implementation and retain the underlying research hypothesis.

## 2.4 The trunk is missing an important class of observable information

`encode_trunk()` consumes:

```python
board_tiles
board_is_blank
cross_sets
cross_scores
anchors
my_rack
unseen_counts
scalars
```

There is no explicit history of opponent decisions.

In particular:

- No opponent's previous move geometry.
- No history of tiles played by each player.
- No opponent exchange counts beyond what can be inferred indirectly.
- No record of previous opportunities the opponent declined.
- No sequence of board states.
- No public evidence about what the opponent retained.

This is a genuine information bottleneck.

Two historically different games can produce the same current observation while implying different distributions over the opponent's rack.

Formally, your current observation \(x_t\) generally fails the sufficiency condition

\[
P(R_{\mathrm{opp}}\mid x_t,H_t)
=
P(R_{\mathrm{opp}}\mid x_t),
\]

where \(H_t\) is the observable history.

A larger trunk cannot recover information absent from its input.

This is especially relevant because leave-preserving CRN is already trying to improve the network's implicit opponent-rack model.

The teacher has access to a hidden variable that the student has very little opportunity to infer.

### Recommended fix

Record the last two to four public actions, using:

- Player identity relative to the mover.
- Move type.
- Placed tiles and positions.
- Number exchanged, where publicly observable.
- Score.
- Rack size and bag size at that turn.
- Optional historical board representations.

Train an auxiliary opponent-rack prediction head using actual self-play racks as training-only targets.

Start with expected counts and presence probabilities for all 27 tile types. Evaluate against a uniform unseen-pool baseline using held-out likelihood and calibration.

Eventually use a learned distribution to generate CRN worlds.

This is entirely compatible with zero-prior self-play. The system learns rack inference from its own games.

## 2.5 The model scaling experiment scales the wrong components

The 1.78M → 4.30M experiment increases:

```python
d_model: 192 → 256
n_layers: 4 → 6
d_ff: 576 → 768
```

But the action representation remains:

```python
d_sq_proj = 64
d_leave_static = 128
d_leave_ctx = 32
d_q_hidden = 256
```

And the same pooling operations remain intact.

The proposed 14M model appears to preserve those same bottlenecks.

So far, your capacity experiments ask whether a more powerful **pre-move encoder** helps a fixed action decoder.

They don't establish that the overall architecture has sufficient capacity.

I would test a component-specific scaling arm:

| Component | Current | Proposed |
|---|---:|---:|
| Transformer | 4L × 192 | 4L × 192 |
| Square projection | 64 | 96 |
| Contextual leave projection | 32 | 64 |
| Q hidden | 256 | 384 |
| Square-letter interaction | Additive | Learned multiplicative |
| Action-conditioned attention | None | Optional small block |

Increasing these dimensions has a per-move inference cost. Measure that cost against the 6L model, particularly during CRN generation.

## 2.6 The spatial auxiliaries are less expressive than their names suggest

In `compute_spatial_aux_losses()`:

```python
l_my_win = _masked_bce(
    spatial_logits[:, :, 2],
    my_target,
    empty_sq * is_win,
)
```

This learns approximately:

\[
P(\text{placed at square }i\mid s,\text{win}).
\]

Likewise, the opponent head learns conditional opponent placement probabilities.

These are useful representation-learning tasks, but they are:

- One-turn targets.
- Conditioned on the historical behavior policy.
- Computed from the pre-move representation.
- Independent of the candidate action being evaluated.

They are considerably weaker than move-conditioned future square-fate targets.

A strong next auxiliary would estimate

\[
P(\text{opponent plays square }i\mid s,a)
\]

from the existing CRN simulations.

You already generate the opponent's actual reply in every world. You discard almost all of that information apart from its score and eventual value.

That is expensive supervision going unused.

## 2.7 The ranking rule is an explicit strategic heuristic

`compute_rank_score_from_wp()` implements:

```python
hi_score = hi_thresh + (1.0 - hi_thresh) * wp_f + 0.02 * sp_sig
lo_score = lo_thresh * wp_f + 0.02 * (sp_sig - 1.0)
```

Together with:

```python
hybrid_bag_threshold = 21
```

this means your agent explicitly switches objectives according to bag size and predicted win probability.

Within the saturated region, differences in spread can outweigh genuine differences in win probability.

For example, both of these candidates lie in the high-WP regime:

| Candidate | Predicted WP | Predicted spread |
|---|---:|---:|
| A | 100% | +5 |
| B | 98% | +20 |

The current formula gives approximately:

- A: 1.01025
- B: 1.01040

It selects B.

This is a deliberate calibration workaround, although it introduces a preference that can sacrifice predicted wins.

I understand why you implemented it. WDL predictions saturate, and spread supplies useful gradients.

But this is relevant to the project's strict zero-prior claim. You currently have a learned evaluation function combined with handcrafted ranking and exploration rules.

If your definition prohibits all handcrafted strategic preferences, you need to clean this up eventually.

A learned distribution over final spread, with WP derived from that distribution, would be a much more principled solution.

---

# 3. CRN improvement operator audit

## 3.1 The two-ply bootstrap is conceptually strong

Your reasoning about returning to the original mover is correct.

A one-ply bootstrap using the next player's observation can discard crucial information about the original mover's retained rack.

The two-ply operator allows the evaluator to see:

- The original mover's resulting rack.
- The actual sampled draw.
- The opponent's chosen reply.
- The resulting board.
- Updated unseen counts.
- Updated score and turn information.

This is an excellent domain-specific use of self-play simulation.

CRN across candidates is also exactly the right variance-reduction idea for this environment.

For candidates \(a,b\),

\[
\operatorname{Var}(\hat Q_a-\hat Q_b)
=
\frac{\sigma_a^2+\sigma_b^2-2\rho\sigma_a\sigma_b}{R}.
\]

With similar candidate variances, high positive correlation can dramatically improve precision.

For illustration, if each rollout has a 30-point standard deviation:

| Cross-candidate correlation | SE of difference, R=12 | R=16 | R=32 |
|---:|---:|---:|---:|
| 0.0 | 12.25 | 10.61 | 7.50 |
| 0.8 | 5.48 | 4.74 | 3.35 |
| 0.95 | 2.74 | 2.37 | 1.68 |
| 0.99 | 1.22 | 1.06 | 0.75 |

The actual variances and correlations haven't been supplied. Measuring these is essential because many strategically important decisions differ by only 1–3 points.

The current description of these labels as “ultra-low-variance” is unsupported by the available measurements.

## 3.2 Critical flaw — candidate selection silently reduces neural breadth

In `_select_candidates()`:

```python
if self.include_greedy_and_exch and K >= 3:
    n_core = K - 2
```

You reserve up to two slots for:

- The best exchange according to neural score.
- The highest raw-score play.

The effective guaranteed neural breadth is therefore:

| Advertised K | Guaranteed neural candidates | Potential reserved fraction |
|---:|---:|---:|
| 4 | 2 | 50% |
| 6 | 4 | 33% |
| 8 | 6 | 25% |
| 16 | 14 | 12.5% |

Unused slots are filled from the neural ranking, so the actual breadth varies.

The concern is particularly severe for the `K=4,R=32` teacher measurements.

You may be spending 32 simulations confirming that an obviously inferior exchange is inferior while excluding the third-ranked neural move.

This also biases the distribution of pairwise training examples.

For `K=8`, two reserved candidates participate in 13 of the 28 unordered candidate pairs — **46% of all pairwise relationships**.

The model may devote substantial gradient budget to distinguishing easy, strategically irrelevant alternatives.

### What I would change

Separate the objectives:

- **Improvement evaluation:** pure neural top-K.
- **Distillation:** neural top-K plus explicitly budgeted exploratory candidates.
- **Exploration:** prefer uncertainty, model disagreement, or randomized neural sampling.

If you retain forced exchange coverage, measure its actual utility:

```text
fraction of positions where reserved exchange wins
fraction where reserved raw-score move wins
fraction where excluded neural candidate wins
mean independent-world regret of excluded candidates
```

These numbers would immediately tell you whether the reserved slots are worth their price.

The raw-score reservation is also another handcrafted strategic preference under a literal interpretation of zero-prior.

## 3.3 Your greatest hidden algorithmic risk is proposal blindness

The teacher's value estimate is restricted to:

\[
a\in C_K(s;\theta).
\]

Even a perfect evaluator cannot recover the best move when that move is excluded by the proposal network.

The same network participates in:

1. Generating self-play states.
2. Proposing root candidates.
3. Choosing opponent responses.
4. Choosing subsequent continuation moves.
5. Evaluating bootstrap leaves.
6. Providing the student initialization.

This creates strongly correlated errors.

Suppose the network systematically undervalues a certain defensive move by eight points.

It ranks 17th.

The teacher never evaluates it.

The student receives no evidence that it is good.

The next generation continues to rank it 17th.

**Additional worlds and larger training sets do virtually nothing for this class of error.**

This is probably the most dangerous long-term limitation of the current improvement loop.

### Missing experiment — candidate recall

On 5,000–20,000 held-out training-distribution positions:

1. Form a broad reference set of 24–48 candidates from multiple neural checkpoints and exploration.
2. Evaluate candidates using a substantially stronger reference procedure.
3. Use independent worlds to validate close decisions.
4. Calculate:

\[
\operatorname{Recall@K}
=
P(a^*_{\mathrm{ref}}\in C_K)
\]

and

\[
\operatorname{Regret@K}
=
E\left[
V(a^*_{\mathrm{ref}})
-
\max_{a\in C_K} V(a)
\right].
\]

Report by game phase.

Regret is the more important metric because many moves are effectively tied.

A missing 0.5 points per decision across approximately 12 decisions per game is already six points per game — on the scale of your entire current advantage over HastyBot.

The purpose of the reference set is to estimate proposal failure. Its winner remains an approximation to the true optimum.

## 3.4 `R=12 → 16` is a surprisingly small improvement

Under ordinary Monte Carlo scaling:

\[
\frac{SE_{16}}{SE_{12}}=\sqrt{\frac{12}{16}}=0.866.
\]

You pay 33% more world simulations for approximately 13.4% lower standard error.

Meanwhile, `K=6 → 8` increases breadth by another 33%.

The combined `K×R` expense increases by 77.8%.

That may be justified, but you haven't measured whether the extra samples are being allocated effectively.

### Better allocation at the same nominal compute

Try a two-stage procedure:

```text
Stage 1:
    K = 16
    R = 4
    Cost = 64 candidate-world evaluations

Stage 2:
    Retain four competitive candidates
    Add 16 shared worlds
    Cost = 64 candidate-world evaluations

Total = 128
```

Compare with fixed `K=8,R=16`, also 128 candidate-world evaluations.

The adaptive scheme:

- Doubles initial breadth.
- Evaluates finalists across 20 worlds.
- Avoids extensive sampling of obvious losers.

There are two caveats.

First, four initial worlds may eliminate genuinely strong high-variance moves. Test several schedules.

Second, selecting finalists and reusing the same noisy samples introduces selection effects. Store the additional independent-world estimates separately and use them for unbiased diagnostic comparisons and carefully constructed training targets.

Do not blindly treat adaptively selected pooled means as ordinary fixed-sample labels.

## 3.5 The C leave-preserving implementation is conceptually sound, with important qualifications

The relevant section is `vec_fork_crn_item()` in `magpie_rl.c`, approximately lines 1680–1780 of your supplied excerpt.

The intended procedure is good:

1. Copy the parent game.
2. Retrieve the opponent's actual previous retained tiles.
3. Return their random refill to the bag.
4. Resample the refill.
5. Preserve the candidate-aligned bag draws.
6. Simulate the candidate.

The exchange-specific handling is particularly thoughtful:

```c
if (src->last_was_exchange[opp_idx]) {
    ...
    bag_draw_letter(...)
    ...
    draw_to_full_rack(...)
    ...
    bag_add_letter(...)
    bag_seed(...)
}
```

Excluding exchanged tiles from the immediate replacement draw matches the intended game dynamics, assuming underlying engine semantics and tracking are correct.

### Important distinction — leave preservation is privileged supervision

At a fixed deployment observation \(x\), the relevant action value is

\[
Q(x,a)
=
E_{L\mid x}
\left[
E_{D\mid L,x}
G(x,a,L,D)
\right],
\]

where \(L\) is the opponent's retained leave and \(D\) represents future draws.

Your leave-preserving estimator takes one actual \(L\) and averages over several \(D\).

Under appropriate sampling assumptions, pointwise self-play regression can still recover the conditional mean across sufficiently varied examples.

That is legitimate training-only privileged supervision.

However, the variance has a component that increasing `R` cannot eliminate:

\[
\operatorname{Var}(\hat Q\mid x)
=
\operatorname{Var}_{L\mid x}
\left(E[G\mid x,L]\right)
+
\frac1R E_{L\mid x}
\left[\operatorname{Var}(G\mid x,L)\right].
\]

The first term remains even at infinite `R`.

This is central to your next scaling decision.

**Sixteen worlds with one fixed opponent leave are not sixteen independent samples of the opponent-rack posterior.**

Increasing the number of independent public positions may be more valuable than increasing world count.

### Another subtlety — the opponent policy changes

The preserved leave comes from your self-play policy. The deployment opponent may retain different tiles in the same circumstances.

Consequently, the estimator can become specialized to your own policy's leave distribution.

That is a reason to introduce a historical-checkpoint opponent pool and learned rack inference.

### C-side issues I would fix or verify

| Issue | Severity | Diagnosis |
|---|---|---|
| `dst_vec < src_vec` | Confirmed C portability bug | Relational comparison of unrelated allocated objects has undefined behavior under standard C. Use an explicit lock-order ID. |
| Silent failed exchange removal | Medium | `bag_draw_letter()` failures are tolerated. Unexpected failures should be counted and investigated. |
| Silent leave-subset fallback | Medium | A tracking failure becomes a uniform-resampling example without visibility. |
| `bag_seed()` canonicalization | Critical verification | Public inference must be invariant to the actual hidden partition and bag order for identical public observations and world seeds. |
| Exchange candidate alignment | Verification | Verify that candidate exchanges preserve correct draw distributions and intended CRN coupling. |
| Leave metadata lifecycle | Verification | The omitted play/reset tracking code must correctly handle passes, exchanges, partial refills and game resets. |

I would add counters for every fallback and invariant violation.

I would also add a metamorphic test constructing two games with identical public observations and different hidden rack/bag partitions. With `preserve_opp_leave=False`, identical world seeds should produce identical public simulation outcomes under matched deterministic choices.

That test is more valuable than another ordinary CSR parity test.

## 3.6 `bag == 0` is deterministic, but your evaluation is not exact

Both the notes and code comments blur this distinction:

```python
r_eff = 1 if bag_i == 0 else R
```

Correct. No unknown rack partition remains.

But:

```python
act2, wdl2, sp2 = self.policy.best_move_values(...)
```

and the equivalent four-ply leaf are still neural approximations.

At `bag == 0`, you have exact hidden information and approximate continuation play.

Four-ply greedy neural simulation can still miss:

- A forced winning sequence.
- A resource-denial move.
- A necessary pass.
- A blocking sequence.
- A tactical going-out variation.

This is a particularly attractive opportunity because exact rule-based search can deliver high-quality training labels without external strategic knowledge.

## 3.7 Bootstrap maximization bias

The neural leaf evaluator chooses a move using the same model that supplies its value.

Classic maximization bias applies:

\[
E[\max_a(Q_a+\epsilon_a)]
\geq
\max_a Q_a.
\]

The impact varies by candidate because different resulting boards have different numbers of plausible moves and different prediction uncertainty.

There can also be offsetting errors from the opponent's approximate maximization. Cancellation cannot be assumed.

The model may systematically favor positions in which it overestimates its future options.

A low-cost experiment is a Double-Q-style leaf evaluation:

- Network A selects the continuation action.
- Network B evaluates that action.
- Swap A and B on alternating batches.

Use independently trained checkpoints or the 1.78M and 4.30M models, which currently have similar strength.

Their error correlation will determine how much this helps. Measure that correlation on held-out solved positions and deep-rollout targets.

I would prioritize this above another unconditional increase in rollout depth.

---

# 4. Distillation and replay audit

## 4.1 The loss design is broadly good

`compute_sim_distill_losses()` gets several difficult details right:

- Padding is masked correctly.
- Teacher WDL distributions are preserved.
- The spread target uses the correct normalization.
- Pairwise differences are computed within each state.
- Pairwise loss is normalized per state.
- Opponent-reply loss accounts for the probability of a reply.
- There is a direct pointwise objective anchoring absolute value.

Learning conditional differences between actions is particularly important here. It largely removes common game-level noise and forces the action head to learn residual equity.

I would preserve the general structure.

## 4.2 The “unbiased MSE” description is incorrect

The implementation uses:

```python
F.smooth_l1_loss(..., beta=1.0)
F.smooth_l1_loss(..., beta=0.5)
```

For spread, these correspond to transition points of:

- 100 points for pointwise spread errors.
- 50 points for pairwise spread-difference errors.

The objective behaves quadratically within these regions.

Outside them, it becomes linear. With asymmetric noise or systematic outliers, the population optimum of SmoothL1 need not equal the conditional mean.

Furthermore, CRN targets inherit bootstrap bias and approximate-policy bias independently of the loss.

The practical decision may be completely fine. The documentation should stop calling the resulting estimates unbiased.

Add these metrics:

```text
fraction of pointwise residuals exceeding 100 pts
fraction of pairwise residuals exceeding 50 pts
signed mean residual by bag size
signed mean residual by candidate rank
signed mean residual by number of legal moves
```

That will tell you whether robust clipping actually affects the estimand.

## 4.3 Your pairwise loss is mostly centered value regression

For errors \(e_i=\hat q_i-q_i\), in the quadratic regime:

\[
\frac{1}{K(K-1)}
\sum_{i\ne j}(e_i-e_j)^2
=
\frac{2K}{K-1}
\frac1K\sum_i(e_i-\bar e)^2.
\]

This is useful.

It also means that most of the current pairwise objective is mathematically equivalent to removing common state-level error and regressing centered candidate values.

It does not inherently prioritize the best move.

A model can achieve excellent centered regression while repeatedly swapping first and second place.

Conversely, an obviously inferior exchange with a large residual can dominate the gradient despite having no influence on gameplay.

### Recommended experiment

Keep the existing pointwise loss and most of the centered regression loss.

Add a small decision-focused component using competitive candidates with uncertainty estimates.

For instance:

\[
L_{\mathrm{decision}}
=
-\sum_i \pi_T(i\mid s)\log\pi_S(i\mid s).
\]

Construct teacher probabilities from simulated advantages and their uncertainty, instead of hard argmax labels from 12 noisy worlds.

The current files don't save enough information to do this properly.

## 4.4 You are discarding the statistics that make CRN valuable

`sim_distill_fields()` stores:

```python
sim_spread
sim_wdl
sim_opp_reply_score
sim_has_opp_reply
```

All aggregated means.

It does not store:

- Per-candidate rollout variance.
- Within-world candidate covariance.
- Standard error of candidate differences.
- Probability of outperforming the base move.
- Distribution of reply scores.
- Probability of terminal resolution.
- Bootstrap versus exact-outcome frequency.

For CRN, the covariance is especially important.

Two candidates might each have noisy absolute values while their difference is exceptionally precise.

You cannot recover that from marginal means.

### Storage cost

For `K=8`, a symmetric covariance matrix has 36 unique elements.

Storing those as FP32 requires:

\[
36\times4=144\text{ bytes/state}.
\]

For two million states:

\[
288\text{ MB}.
\]

The existing sim schema is approximately 4,387 bytes per state, so this costs roughly **3.3% additional storage**.

That's exceptionally cheap.

Alternatively, store per-candidate moments relative to candidate zero, which is even smaller.

The simulated world axis already exists during generation. Accumulate the necessary statistics before discarding it.

**This is one of the highest-return changes in the repository.**

## 4.5 The training diagnostics are misleading

There are two concrete metric inconsistencies.

### `distill_top1_acc` ignores hybrid ranking

Inside `train_sim_distill()`:

```python
pred_masked = d_sp.float().masked_fill(~v_mask, -1e9)
targ_masked = sim_batch["sim_spread"].float().masked_fill(
    ~v_mask, -1e9
)
```

This measures agreement in **spread argmax**, even when the deployed model ranks moves by WP.

It is also computed on a current training minibatch.

The metric is therefore a weak indicator of policy improvement.

### `generate_sim_distill_data()` doesn't reproduce the teacher's ranking

The generator computes:

```python
best_k = int(np.argmax(wp_k))
```

Whereas the teacher uses:

```python
compute_rank_score_from_wp(wp_k, sp_k)
```

These can disagree in saturated states.

`top1_changed_rate` and `mean_top1_gain_pts` consequently describe a slightly different operator.

The gain estimate is also affected by winner's curse because winning candidates are selected and measured on the same simulated results.

### Replace with four held-out diagnostics

| Metric | Purpose |
|---|---|
| Hybrid policy agreement | Does the student reproduce actual decisions? |
| Independent-world policy regret | How much value does disagreement cost? |
| Pairwise error on close candidates | Can the model resolve meaningful choices? |
| Exact bag-zero policy regret | Does it understand deterministic late-game play? |

Stratify each by bag size and current lead.

I would trust these more than raw training loss for diagnosing a plateau.

## 4.6 Replay is simultaneously useful and dangerous

Your stale-replay diagnosis is plausible.

The original buffer mixes policies ranging from Greedy through approximately 49% Hasty strength.

The new buffer contains:

- 40% Greedy/exploratory samples.
- 60% fresh neural samples.

The new neural replay itself includes:

```bash
--top-k-prob 0.20
--epsilon 0.02
--exchange-boost 0.35
--random-opening-plies 1
```

These are behavior policies with meaningful exploration.

The outcome labels teach the consequences of continuing under those policies. Those consequences can differ substantially from strong greedy continuation.

This creates incompatible targets:

\[
Q_{\text{replay}}(s,a)
\neq
Q_{\text{CRN}}(s,a).
\]

The disagreement is especially problematic in positions where future tactical accuracy is essential.

A defensive move that wins under accurate continuation may fail under exploratory continuation. Conversely, a risky position can benefit from future opponent mistakes.

Also, `replay_weight=0.5` means half the scalar multiplier on replay loss. It doesn't establish a 50% gradient contribution.

### My preferred replay recipe

Keep broad input coverage, but separate role and supervision.

| Source | WDL/spread supervision | Spatial/behavior auxiliaries |
|---|---|---|
| Fresh CRN | Full | Add rollout-derived auxiliaries |
| Fresh neural replay | Moderate | Full |
| Old Greedy replay | Low or zero | Retain selectively |
| Solved endgames | Full | Optional |

Measure the cosine similarity between CRN and replay gradients on:

```python
model.blocks[-1].fc2.weight
model.q_move_fc1.weight
model.spread_head.weight
model.wdl_head.weight
```

You already have an auxiliary gradient-norm mechanism.

Extend it to measure disagreement between the two principal supervision sources.

If the action-head gradients frequently point in opposing directions, that is stronger evidence for changing replay than another blind loss-weight sweep.

## 4.7 Your loss ablation was confounded

The `r3-04-recipe-lowrep-crn-distill` run simultaneously changed:

```text
replay_weight: 0.50 → 0.15
pair_weight:   10   → 15
```

This doesn't isolate either variable.

More importantly, the value of old replay at 100k CRN states need not resemble its value at two million CRN states.

At the H100 scale, the learner sees about 16 million candidate labels per nominal epoch.

I would preserve the current recipe as the reference control, but I wouldn't describe it as settled.

---

# 5. H100 infrastructure audit

There are several material issues in the runbook.

## 5.1 Confirmed error — the CRN dataset is loaded onto every GPU

`H100_RUNBOOK.md` states:

> GPU VRAM is only ~15–20 GB/rank.

But `train_sim_distill()` does:

```python
sim_ds = InMemorySimDistillDataset(
    ...,
    device=device if device.type == "cuda" else None,
)
```

Then:

```python
self.to_gpu(device)
```

And inside `to_gpu()`:

```python
tensors[k] = torch.from_numpy(src).to(dev)
...
self.data = {}
```

The entire CRN dataset is copied to each GPU. The temporary CPU arrays are subsequently released.

The exact sim schema at `K=8` is approximately:

| Component | Bytes/state |
|---|---:|
| Board observations and scalars | 3,666 |
| Candidate count | 1 |
| Eight moves and targets | 720 |
| **Total** | **4,387** |

Two million states require approximately:

\[
2,000,000 \times 4387
=
8.774\text{ GB}
\]

per GPU, or 8.17 GiB.

The replay loader receives the same CUDA device argument. Its implementation is missing, so I cannot verify its residency, although similar behavior would be unsurprising.

If the approximately 17–20 GB replay dataset is also resident, you're looking at roughly **26–29 GB per GPU just for datasets**, before activations, compiled graphs, optimizer state and temporary buffers.

An 80GB H100 should probably accommodate this. The runbook's mental model is wrong.

Also, adding `mmap_mode="r"` to `np.load()` won't provide useful direct memory mapping of the constituent arrays inside these `.npz` archives. Use standalone `.npy` files, an appropriate indexed storage format, or explicit sharding.

### Recommended solution

Shard by DDP rank, preferably with a balanced random assignment of examples.

At world size eight:

- CRN residency becomes approximately 1.1 GB/GPU.
- Replay residency becomes approximately 2–2.5 GB/GPU if similarly sharded.
- Host read amplification falls substantially.

With rank-local datasets, adjust `steps_per_epoch` accordingly. The current global-size division would otherwise divide by world size twice.

## 5.2 DDP sampling gives approximately 66% coverage in the first epoch

Each rank creates its own independent permutation:

```python
gen_torch.manual_seed(cfg.seed + rank * 7919)
sim_perm = torch.randperm(n_sim, ...)
```

One nominal epoch consumes approximately one-eighth of each rank's permutation.

The expected fraction of unique states observed across ranks after one nominal epoch is:

\[
1-\left(1-\frac18\right)^8
\approx 65.64\%.
\]

Thus, about 34% of the dataset is unseen after the first nominal epoch.

After six nominal epochs, since each rank has traversed roughly three-quarters of its independent permutation, the expected unseen fraction is approximately:

\[
(1-6/8)^8
=
0.00153\%.
\]

So this isn't a severe six-epoch coverage disaster. It does create unnecessarily uneven sample counts and distorts early checkpoint comparisons.

Use one shared global permutation per epoch with disjoint rank slices, or rank-local balanced shards.

## 5.3 The EMA schedule changes substantially in sample units

At `ema_decay=0.998`, the approximate steady-state EMA half-life is:

\[
\frac{\ln(0.5)}{\ln(0.998)}
\approx346\text{ updates}.
\]

| Configuration | Global sim batch | EMA half-life in sim states |
|---|---:|---:|
| Spark | 256 | 88,600 |
| H100 DDP | 2,048 | 708,600 |

You are smoothing across eight times more samples.

For the planned two-million-state training run:

```python
steps_per_epoch = 2_000_000 // 2048 = 976
total_steps = 976 * 6 = 5856
```

An EMA half-life of 346 steps is about 0.35 nominal epochs.

This might be appropriate. It requires deliberate consideration, particularly given the warm starts and substantial changes in teacher quality.

The omitted `_ModelEMA` implementation may apply an early-step correction.

Compare raw and EMA checkpoints on held-out policy regret. Don't assume the Spark decay transfers optimally.

## 5.4 Your H100 throughput arithmetic is optimistic

Using the measured leave-preserving generation rate:

```text
15.5 states/sec
```

and the assumed aggregate speedup:

```text
45–60×
```

you obtain:

\[
697.5–930\text{ states/s}
\]

for the original configuration.

Adjusting for `K×R`:

\[
\frac{8\times16}{6\times12}=1.778
\]

gives approximately:

\[
392–523\text{ states/s}.
\]

That implies **64–85 minutes for two million states**, before accounting for the broader four-ply region and other scaling effects.

The `R_eff=1` endgame optimization and different batching efficiencies complicate the estimate, but the advertised 500–800 states/s is more optimistic than the supplied measurements directly support.

Furthermore, your own sequential timing model implies:

\[
S_8=
\frac{8}
{\frac{0.954}{S_{\mathrm{GPU}}}
+
\frac{0.046}{S_{\mathrm{CPU}}}}.
\]

For eightfold GPU acceleration and per-GPU CPU throughput of 60–80% of Spark's:

\[
S_8\approx41–45\times.
\]

For tenfold GPU acceleration, approximately 46–52×.

I would plan around **7–10 hours of wall time**, with six hours representing a favorable execution.

## 5.5 The Python accumulation loop is a potential new bottleneck

In `_flush_chunk()`:

```python
for s in range(n_used):
    ci = int(slot_ci[s])
    k = int(slot_k[s])
    sum_spread[ci, k] += float(leaf_sp[s])
    sum_wdl[ci, k] += leaf_wdl[s]
    cnt_worlds[ci, k] += 1
```

At two million states and a nominal 128 candidate-world evaluations per state, that's up to 256 million slot-level updates per generation.

Actual counts are lower due to terminal states, short move lists and bag-zero compression.

Still, this is exactly the kind of Python work that can become visible when GPUs accelerate.

Vectorize the scatter reductions using grouped array operations, `np.bincount` or native reductions. Profile again on H100 with synchronized measurements.

Also profile:

- GPU-to-CPU synchronization in `_select_candidates`.
- NumPy sorting and partitioning per parent.
- Slot packing.
- CSR movement.
- `torch.compile` overhead.
- Time spent by seven idle ranks during rank-zero evaluation.

The reported 95.4% neural inference share on Spark doesn't establish the future H100 bottleneck.

## 5.6 Other operational issues

I would fix these before renting:

- Bare `torchrun` commands assume a correctly activated environment. Use the project virtual environment explicitly.
- The replay generation loops use bare `wait`. Capture and verify every child exit status.
- Verify worker output shard counts and total state counts before training.
- Resolve the contradictory gen0 game/sample counts in Phase 1.
- Ensure the backup script actually retrieves the leave-preserving checkpoint.
- Give the throughput smoke test its own generation/worker seed and output directory.
- Persist teacher checkpoint hashes, ranking settings, candidate-selection settings, and RNG configuration in shard metadata.
- Ensure each changed teacher configuration is recorded in the ledger, including expensive teacher-only evaluations.

The existing metadata records `K`, worlds, depth and preservation, but it doesn't provide complete provenance for reproducing a shard.

---

# 6. What will the current recipe actually top out at?

## 6.1 Extrapolating the observed improvement

The most recent cleanly measured progress is:

```text
VAL:  52.45 → 52.98   +0.53 pp
TEST: 52.64 → 53.16   +0.52 pp
```

Assuming three more generations:

| Assumption | Additional WR | Final WR, starting at 53.39% |
|---|---:|---:|
| Gains halve each generation, starting at +0.53 | +0.93 pp | 54.32% |
| Constant +0.53 each generation | +1.59 pp | 54.98% |
| +1.0, +0.7, +0.5 | +2.20 pp | 55.59% |
| +1.5, +1.0, +0.7 | +3.20 pp | 56.59% |

The 16.7× increase in states per generation may unlock larger improvements, particularly for the 4.30M model.

It may also reveal that your remaining error is highly systematic.

The first 100k CRN states already delivered a remarkable improvement. The following 120k delivered a much smaller one.

I anticipate a significant improvement from the first large-data generation, with smaller subsequent increments.

| Generation | Central forecast |
|---|---:|
| Current leave-preserving Gen 2 | 53.39% VAL |
| H100 Gen 3 | 54.1–54.7% |
| H100 Gen 4 | 54.5–55.2% |
| H100 Gen 5 | 54.8–55.7% |

These ranges are illustrative forecasts, with much wider uncertainty than the evaluation CIs.

## 6.2 The gap to macondo-tf is larger than it looks

Against the stronger reported macondo-tf benchmark:

\[
58.42-53.16=5.26\text{ pp}.
\]

Equivalent logistic gap:

\[
59.1-22.0\approx37.1\text{ Elo}.
\]

Using your observed late-stage spread/WR relationship, I would estimate the required improvement at approximately **11–17 points per game**, or roughly **0.9–1.4 points per decision** across twelve decisions.

This is attainable in principle.

It is also considerably larger than the entire improvement from Rung 2b through CRN Gen 2.

A useful sanity check comes from the phase analysis:

```text
pre_end: −1.48 points/game
```

Completely eliminating that observed deficit would recover roughly 0.5–0.7 pp under a simple local conversion.

Even improving that phase by four points per game would probably leave most of the macondo-tf gap intact.

The phase score accounting isn't causal — a move in one phase can generate consequences in another — but it strongly suggests that a pre-endgame-only solution is insufficient.

You need widespread improvements in ordinary midgame equity.

---

# 7. Competitive assessment

## 7.1 ZeroBerry versus macondo-tf

The largest structural differences are:

| Property | ZeroBerry | macondo-tf, as described |
|---|---|---|
| Root candidates | All legal moves scored by neural Q | Static-equity prefilter |
| Main representation | Pre-move board | Resulting board |
| Leave information | Explicit retained counts | Post-move evaluation |
| Post-move cross-checks | Implicitly inferred | Available to resulting-state encoder |
| Training source | Self-play and own CRN | Massive HastyBot-generated corpus |
| Data scale | Millions of samples | 54M–81M games |
| Inference cost | Very low | Multiple resulting states |
| Strategic priors | No conventional equity tables | Conventional candidate prefilter |

The three biggest advantages I attribute to macondo-tf are:

1. Direct access to the post-move board.
2. Far greater trajectory diversity.
3. A mature proposal mechanism that protects candidate recall.

The third advantage is surmountable. Your Q-network is already a capable legal-move proposal model.

The first is where I suspect the current network leaves the most strength on the table.

### Why after-state evaluation is attractive

Consider two equal-score plays with similar leaves.

To distinguish them, your pre-move model must effectively infer:

- The resulting cross-check updates.
- New hook possibilities.
- Newly occupied premium squares.
- New anchors.
- Potential replies.
- How those changes interact with plausible opponent racks.

Your environment can often compute the first four essentially exactly.

Making the network learn to approximate those deterministic game-rule transformations consumes capacity that could be devoted to strategy.

A zero-prior model can use the resulting board without violating any of your principles.

### My recommended architecture

```text
                  Public observation
                          │
                  ZeroBerryQNet
                          │
                Score all legal moves
                          │
                 Neural top 8–16
                          │
             Deterministic after-states
                          │
               After-state Transformer
                          │
           Expected WDL and residual spread
                          │
                     Best move
```

The after-state should contain:

- Resulting board, blanks and premium layout.
- Exact resulting anchors and cross-checks.
- Mover's retained leave.
- Updated public score.
- Number of tiles to draw.
- Public unseen pool.
- Public history, when available.

**Do not feed the realized hidden refill or true opponent rack to this deployment model.**

This should be an original-mover after-state value before unknown draws are revealed.

A useful formulation is:

\[
Q(s,a)
=
\operatorname{lead}(s)
+
\operatorname{score}(a)
+
V_\phi(\operatorname{afterstate}(s,a)).
\]

The residual predicts future score differential.

### Preserving the single-pass objective

If single-pass inference remains scientifically important, keep two tracks:

- **ZeroBerry-Q:** the original encode-once student.
- **ZeroBerry-AS:** a stronger after-state evaluator serving as teacher and competitive engine.

Distill AS into Q and report them separately.

A middle-ground design can use sparse action-conditioned updates to shared board representations, preserving one trunk evaluation and inexpensive candidate-specific processing.

I think a zero-prior AS model trained with sufficiently strong CRN targets has a credible route to the supplied 58.4% benchmark.

## 7.2 ZeroBerry versus Scribblez

Scribblez, as described, is attacking several distinct sources of strength.

| Capability | Current ZeroBerry |
|---|---|
| Learned move evaluation | Strong |
| After-state evaluation | Missing |
| Learned opponent rack belief | Missing |
| Draw/luck correction | Missing |
| Future square-fate prediction | Limited one-turn pre-move version |
| Going-out continuation | Implicit |
| Deterministic endgame solving | Missing |
| Pre-endgame solution procedure | Limited four-ply neural simulation |
| Continuous policy improvement | Early evidence |
| Online search | Available experimentally |

The core concern is compounding disadvantages across independent mechanisms.

A strong static evaluator can outperform another static evaluator through superior board understanding. Against an engine combining stronger board understanding, informed hidden-state sampling, and tactical solving, substantially more is required.

There is no supplied directly comparable numerical Scribblez benchmark that justifies assigning it a specific Elo or WR.

I would avoid claiming proximity until you have direct matches.

### Can all these mechanisms be built strictly zero-prior?

Yes.

| Mechanism | Zero-prior implementation |
|---|---|
| Candidate prefilter | Own neural Q |
| Opponent rack inference | Supervised on hidden racks from own self-play |
| Luck correction | Learned conditional expectation/control variate |
| After-state evaluation | Exact rule-derived transformations |
| Endgame solver | Exhaustive legal search with exact scoring |
| Move ordering | Own neural network |
| Pre-endgame search | Learned belief plus legal chance transitions |
| Square fate | Self-play future occupancy targets |

There is no inherent requirement for KLV tables or handcrafted static equity.

The distinction is that **zero prior does not require zero search, zero explicit game transitions, or zero learned auxiliary models**.

---

# 8. Top five changes ranked by expected Elo-per-effort

The gain estimates below are my subjective experimental priors relative to an otherwise comparable scaled Q-network. They overlap, could be negative, and should not be added together as a forecast.

Near 55% WR, one percentage point is approximately seven Elo.

| Rank | Change | Plausible gain | Engineering effort | Priority |
|---:|---|---:|---|---|
| **1** | Fix candidate allocation and measure proposal regret | 3–9 Elo | Low | Before H100 |
| **2** | Learned square-letter interactions in Q head | 2–8 Elo | Low | Before H100 |
| **3** | CRN uncertainty statistics, decision-aware distillation and replay separation | 3–10 Elo | Low–medium | Before H100 |
| **4** | Exact bag-zero teacher and stronger late-game targets | 3–9 Elo | Medium | Begin before H100 |
| **5** | After-state reranker or sparse after-state action decoder | 8–22 Elo | Medium–high | Prototype before committing all generations |

The after-state model has the highest absolute upside. The first three have better immediate expected returns per engineering hour.

## #1 — Fix candidate allocation and measure proposal regret

**Files:** `zeroberry/crn_sim.py`, `zeroberry/distill.py`

Implement a selectable candidate strategy:

```python
candidate_mode = "neural_topk"
candidate_mode = "neural_plus_exploration"
candidate_mode = "current_reserved"
```

Run equal-budget comparisons:

| Arm | Configuration | Nominal candidate-world evaluations |
|---|---|---:|
| A | Current reserved K=8, R=16 | 128 |
| B | Pure neural K=8, R=16 | 128 |
| C | Pure neural K=16, R=8 | 128 |
| D | K=16, R=4, then four finalists +16 worlds | 128 |

Use identical sampled parent positions and shared initial world seeds wherever possible.

Measure:

- Candidate recall.
- Independent-world regret.
- Frequency and value of reserved-slot wins.
- Runtime.
- Differences by bag size.
- Differences by current lead.

**Runbook decision:** MODIFY Phase 2. Don't hardcode `K=8,R=16` as the winning configuration before measuring it.

## #2 — Improve the Q head before scaling the trunk

**File:** `zeroberry/models/qnet.py`

Implement zero-initialized square-letter interactions.

Then compare:

| Model | Purpose |
|---|---|
| 1.78M baseline | Control |
| 1.78M + interaction | Isolate action representation |
| 4.30M baseline | Isolate trunk scaling |
| 4.30M + interaction | Test interaction with capacity |

Use the same CRN shard, replay mix and matched optimization settings wherever feasible.

The initial pilot need only use 250k–500k states.

The interaction model should have identical outputs to its parent checkpoint at initialization.

Add unit tests for:

- Move permutation.
- Action-specific placement sensitivity.
- Blank sensitivity.
- Exact warm-start equality.
- Main-diagonal transformation consistency of input construction.

**Runbook decision:** KEEP the capacity pilot. MODIFY it to include action-head improvements. DROP the automatic assumption that a positive 4.30M result makes 14M the next best investment.

## #3 — Save CRN uncertainty and separate replay supervision

**Files:** `zeroberry/crn_sim.py`, `zeroberry/distill.py`

Add fields such as:

```python
sim_spread_cov
sim_wp_cov
sim_terminal_fraction
sim_num_worlds
sim_opp_reply_variance
```

For a lighter implementation, store the per-world differences from the base move and their second moments.

Then:

1. Keep the existing pointwise and pairwise objectives.
2. Add a modest competitive-candidate ranking component.
3. Apply bounded confidence weighting with a variance floor.
4. Separate Greedy replay's auxiliary and outcome contributions.
5. Evaluate using held-out hybrid decision regret.

Be careful with inverse-variance weighting. Unbounded weights can cause deterministic endgames and easy blowouts to dominate learning.

**Runbook decision:** KEEP the current recipe as control. MODIFY the assertion that its precise scalar weights have been validated for million-state training.

## #4 — Replace approximate bag-zero labels with solved labels

**Files:** C engine integration, `crn_sim.py`, `distill.py`

At bag zero:

- The entire remaining rack configuration is known.
- All future legal transitions are deterministic.
- Full-game scoring can be computed exactly at terminal states.

Use exact search with:

- Transposition caching.
- Neural move ordering.
- Proper pass and consecutive-zero rules.
- Exact terminal scoring.
- No conventional equity-based pruning.

Begin with small remaining tile counts and progressively expand coverage.

Record:

```text
fraction of positions solved
neural top-1 exact regret
four-ply teacher exact regret
fraction of solved winners outside neural top-K
fraction of games where move changes win/loss outcome
```

This also creates a valuable benchmark for debugging the entire improvement system.

A solver can initially be used only for training. Your headline player remains single-pass.

**Runbook decision:** KEEP four-ply pre-endgame search provisionally. MODIFY deterministic endgame labeling. DROP the idea that extending fixed depth alone solves endgame accuracy.

## #5 — Build an after-state evaluator

**Files:** New model, C after-state extraction, distillation data path.

The cheapest meaningful experiment is:

1. Take an existing CRN dataset.
2. Construct each candidate's after-state deterministically from its recorded board and action.
3. Train a small after-state evaluator on the same labels.
4. Compare held-out decision regret against the original Q-network.
5. Rerank the original Q-network's top eight moves during validation.

No new multi-million-state simulation campaign is required for the initial architecture comparison if the necessary resulting rule features can be reconstructed from existing records.

Use identical labels to isolate the representation advantage.

If the new architecture wins convincingly, you now have both a stronger competitive player and a stronger teacher for future single-pass students.

**Runbook decision:** MOVE the after-state experiment forward from the post-plateau contingency section. It deserves an early pilot.

---

# 9. The specific H100 runbook I would execute

## KEEP

| Existing provision | Verdict |
|---|---|
| Disjoint training and evaluation seeds | Essential |
| Single final held-out milestone | Essential |
| Paired evaluations | Essential |
| Warm starts from Gen 2 | Good |
| 1.78M and 4.30M capacity comparison | Good |
| Main-diagonal augmentation | Good |
| EMA | Good, monitor schedule |
| Refreshed neural replay | Good |
| Leave preservation for offline training only | Provisional default |
| Four-ply late-game extension | Provisional default |
| Bandwidth caps and frequent artifact backup | Essential |
| Perimeter pooling rejection | Correct |

## MODIFY

| Existing provision | Replacement |
|---|---|
| Generate 2M states immediately | Generate a representative pilot, then promote the winning teacher |
| Fixed `K=8,R=16` | Compare equal-budget breadth and sampling strategies |
| 150–300-pair teacher check | 2k-pair principal teacher screen plus position-level regret |
| 40% Greedy replay with full outcome weight | Test reduced old-policy outcome supervision |
| `replay_weight=0.5` treated as settled | Retain as control and measure actual gradient contribution |
| Independent DDP sampling | Disjoint global permutations or balanced rank-local shards |
| Host-only dataset memory assumption | Explicit HBM and host-memory accounting |
| 4.30M vs 1.78M single-seed gate | Matched seeds and paired differences, with replication for close decisions |
| Spread-only top-1 logging | Actual hybrid decision regret |
| Gen 3 → 4 → 5 automatically | Promotion gated by measured improvement |
| Tentative after-state experiment after plateau | Early controlled architecture pilot |

## DROP

- The 60% sprint expectation.
- The assumption that 150 pairs establish a teacher ceiling.
- The unconditional use of forced raw-score and exchange slots.
- The claim that a 100k-state capacity tie proves a data bottleneck.
- The claim that K/R scaling is already de-risked.
- The implication that four-ply bag-zero evaluation is exact.
- Any automatic full four-ply expansion without measured strength per unit compute.
- Any automatic jump to 14M based solely on a small VAL point estimate.

---

# 10. Proposed sprint schedule

Assuming an approximate eight-hour node allocation:

| Phase | Wall time | Work |
|---|---:|---|
| Bootstrap and profiling | 20 min | Verify checkpoint loading, generation, DDP, memory and throughput |
| Teacher audit | 45 min | Candidate recall, adaptive budget comparisons, matched validation |
| Replay refresh | 25 min | Fresh neural trajectories and balanced replay |
| Gen 3 generation | 75–100 min | Approximately 1.5–2M states using the selected operator |
| Architecture pilot | 60 min | Baseline, interaction, 4.30M and optional AS pilot |
| Gen 4 | 90–110 min | Improved winning teacher and architecture |
| Gen 5 or targeted experiment | 90–110 min | Conditional on Gen 4 progress |
| Final evaluation and backup | 25 min | Canonical held-out match, logs and verification |

This is a budget allocation, not a verified runtime. If throughput disappoints, I would sacrifice Gen 5 before sacrificing teacher diagnostics.

### Promotion criteria

For model comparisons, record per-paired-seed differences. Compute uncertainty directly from those differences.

Avoid subtracting two independently reported confidence intervals.

My practical promotion criteria would be:

- Prefer a candidate with a convincing direct H2H advantage and positive spread.
- Require stronger evidence when the proposed model substantially increases self-play cost.
- Treat very small candidate differences as ties and favor the cheaper model.
- Replicate the important architecture decision with another training seed.
- Track training-seed variation separately from game-seed evaluation variation.

The last point deserves emphasis. Your ±0.56 pp intervals describe uncertainty conditional on a particular trained checkpoint. They tell you very little about variability across independent training runs.

---

# 11. Longer-term roadmap to actually beat macondo-tf and Scribblez

Once the first H100 campaign finishes, I would organize subsequent work into four research programs.

## A. Improve board understanding

Develop the after-state evaluator and learn action-conditioned auxiliary predictions:

- Opponent reply occupancy.
- Future square ownership.
- Going-out probabilities.
- Distribution of future score differential.
- Multi-turn reply score distributions.

All labels can be generated from your own simulations.

## B. Improve hidden-information modeling

Introduce observable action history and train:

\[
P_\phi(R_{\mathrm{opp}}\mid H_t,x_t).
\]

Use actual self-play racks as supervised targets.

Evaluate posterior calibration and downstream CRN strength.

Eventually replace the uniform public rack sampler with a learned sampler constrained by exact unseen counts.

This also provides a principled bridge between leave-preserving offline teachers and deployable online search.

## C. Reduce draw variance

Train a network estimating conditional expected value before and after random draws.

A control variate of the form

\[
G' =
G-\alpha
\left(
V_{\mathrm{postdraw}}
-
E[V_{\mathrm{postdraw}}\mid s,a]
\right)
\]

can reduce Monte Carlo variance when the centering expectation is correctly estimated.

This could improve both training efficiency and online search efficiency. Incorrect centering would introduce bias, so validate it on small exactly enumerable draw distributions.

## D. Introduce exact tactical supervision

Use exact endgame solutions, then expand toward pre-endgame belief-aware search.

For nonempty bags, avoid assuming that the acting player can exploit the identity of hidden tiles in each sampled world. Continuation decisions must respect the information actually available to that player.

That distinction becomes increasingly important as search depth increases.

---

# Bottom line

I think the project has made one genuinely important discovery:

**A small, strictly conventional-equity-free Q-network trained through common-random-number policy improvement can surpass a mature static crossword evaluator with surprisingly little compute.**

That is already a result worth taking seriously.

The next research question is whether the residual errors are primarily statistical or structural.

The current runbook heavily favors the statistical explanation. The code contains substantial evidence for structural limitations:

- Weak square-letter binding.
- Missing after-state legality information.
- Missing public history.
- Restricted candidate discovery.
- Correlated neural bootstrap errors.
- Unmeasured simulation uncertainty.
- Conflicting replay supervision.
- Approximate deterministic endgames.

My recommendation is to **proceed with the H100 sprint after addressing the first three ranked changes**, while preparing solved-endgame and after-state pilots.

My honest expectation is approximately **55% with the unchanged recipe**, with a credible opportunity to achieve **56%+ using a better-designed experiment**.

For 58.4% and beyond, I would invest in a better teacher and action representation before investing in a substantially larger Transformer.

The biggest asset in this repository is the ability to generate your own counterfactual training signals. The biggest missed opportunity is how much of the information from those simulations you're currently throwing away.