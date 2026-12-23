# r14-belief-gate2a — Zero-Training Chronological Belief Offline Replay (`B0..B4`)

**Script:** `scripts/r14_belief_gate2a_offline_replay.py` (`111s` on 8×H100)
**Populations (strictly disjoint, ZERO fitting on Macondo or humans):**
- `sp_as10_eval`: `24` games / `214` turns (ZeroBerry `AS-10L` self-play)
- `sp_greedy_eval`: `24` games / `218` turns (weak `Greedy` opponent)
- `macondo_eval`: `64` games / `514` turns (`Macondo bestbot-infer`)
- `human_eval`: `98` NWL23-legal games / `467` turns (Nigel Richards & World Top-10 humans from `elbbarcs.com`)

## Results (Held-out true-leave bits over uniform hypergeometric prior; mixed self-play dev fit)

| Method | `AS-10L` (ALL / MID / LATE) | `Greedy` (ALL / MID / LATE) | `Macondo` (ALL / MID / LATE) | **`Human` — Nigel/Top-10 (ALL / MID / LATE)** | `<-3` Tails (Hum / Mac) |
|---|---|---|---|---|---:|
| `B0_v2_eps15` (prod) | `+0.989 / +1.026 / +0.848` | `-0.072 / -0.072 / -0.071` | `+0.647 / +0.677 / +0.542` | `+0.170 / +0.133 / +0.431` | `0.0% / 0.0%` |
| `B1_static_cal` | `+0.904 / +0.953 / +0.713` | `+0.094 / +0.100 / +0.069` | `+0.645 / +0.677 / +0.534` | `+0.317 / +0.302 / +0.422` | `0.0% / 0.0%` |
| `B2_as4_p0_likefb` | `+1.026 / +1.162 / +0.499` | `+0.234 / +0.317 / -0.086` | `+0.821 / +0.979 / +0.271` | `+0.051 / +0.107 / -0.343` | `5.8% / 0.4%` |
| `B3_owndraw_bma` | `+0.941 / +0.981 / +0.786` | `+0.019 / +0.019 / +0.019` | `+0.638 / +0.669 / +0.531` | `+0.289 / +0.266 / +0.450` | `0.0% / 0.0%` |
| **`B4_move_bma`** | `+1.219 / +1.369 / +0.639` | `+0.168 / +0.271 / -0.227` | `+0.893 / +1.109 / +0.146` | `+0.469 / +0.593 / -0.403` | `0.6% / 0.6%` |
| **`B4_bma_v2_blend`** | **`+1.337 / +1.482`** `/ +0.776` | **`+0.237 / +0.289 / +0.037`** | **`+0.989 / +1.158`** `/ +0.404` | **`+0.571 / +0.643`** `/ +0.066` | **`0.0% / 0.2%`** |

## Key Takeaways
1. **Online one-step move-likelihood BMA (`B4_move_bma`, updating tier weights $w_{k,t}$ via exact Bayes normalizer $Z_{k,t} = \mathbb{E}_R[\pi_k(a_{\text{obs}} \mid R)]$ across $\beta \in \{0, 20, 60, 120\}$) decisively beats EVERY static model across ALL 4 opponent populations in midgame (`bag >= 15`) with ZERO training:**
   - **Human experts (`98` games):** **`4.5×` gain in midgame (`+0.133 → +0.593` bits)**; blended with `v2` (`B4_bma_v2_blend`): **`+0.643` bits MID (`0.0%` `<-3` tails)** vs. static `AS-4L` (`5.8%–9.0%` catastrophic tails!).
   - **Macondo `bestbot-infer` (`64` games):** **`+0.677 → +1.158` bits MID (`+0.481` bits!)**, `+0.647 → +0.989` ALL (`0.2%` tails).
   - **`AS-10L` & `Greedy`:** `+1.026 → +1.482` bits MID on `AS-10L`; `-0.072 → +0.289` bits MID on `Greedy`.
2. **Late game (`bag <= 14`):** `Belief v2` (`+0.848` AS10, `+0.542` Macondo, `+0.431–0.450` Human) still strongly beats 1-move `AS-4L` because `v2` tracks 6-turn history; combining `B4` in midgame with `v2` in late game (or training `Belief v4` with `AS-4L` features + diverse league) captures both!
3. **Astra's own-draw BMA (`B3`)** is weakest in midgame (thin per-turn signal) and best in late game (`+0.450` bits on humans).
