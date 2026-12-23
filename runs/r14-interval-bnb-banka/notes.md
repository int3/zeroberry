# r14-interval-bnb-banka — Workstream 1e Controlled 5-Arm Bank A Validation (`210` `bag 1–2` Turns)

**Script:** `scripts/r14_validate_interval_bnb.py` (`2090.7s` on 7×H100, rotated & explicitly warmed, `2M` exact ref)
**Soundness Invariant:** **`0` soundness violations** across all `109` proven-ref turns and **`0` interval contradictions** across all `210` turns and all `5` arms (`100%` mathematically sound!).

## Results (`n = 210` non-decided `bag 1–2` turns; `n = 109` `100%` proven `2M`-ref turns)

| Arm | Regret ALL (`bps`, 95% CI) | Regret Proven-Ref (`bps`, `n=109`) | `>100` Misses (Prov / All) | Latency (`mean / p50 / p95` s) | Cert % |
|---|---|---|---|---|---:|
| **`retry_only`** (`no_trunc=False`) | **`83.48 ± 53.0`** | **`0.00 ± 0.0`** | **`0 / 15`** | `17.8 / 8.8 / 65.9` | — |
| `retry_no_trunc` (`no_trunc=True`) | `87.10 ± 61.9` | `100.40 ± 107.4` | `5 / 14` | **`16.4 / 8.8 / 57.8`** | — |
| `int_dual_est` (`mmx=False`) | `111.04 ± 60.3` | `18.48 ± 25.6` | `2 / 19` | `35.0 / 24.2 / 100.0` | `12.9%` |
| `int_nodual_mmx` (`mmx=True`) | `491.66 ± 122.7` | `137.57 ± 86.3` | `13 / 75` | `28.4 / 22.2 / 80.3` | `19.5%` |
| `int_dual_mmx` (`mmx=True`) | `519.27 ± 125.3` | `137.57 ± 86.3` | `13 / 78` | `34.9 / 24.9 / 100.6` | `20.5%` |

## Diagnosed Mechanism & Decision
1. **Why `bag12_minimax_select=True` regressed catastrophically (`+408 to +436 bps` ALL, `+137.6 bps` proven):**
   - At `32k` budget, only `~20%` of turns certify cleanly (`cert_pct = 19.5–20.5%`). On the remaining `~80%` of turns, at least one candidate has an unresolved `U_j = 1.0`, causing minimax regret $R_m = \max(0, \max_{j \neq m} U_j - L_m)$ to degenerate into pure pessimistic `argmax L_m` — systematically preferring mediocre simplifying moves whose endgames finish within `32k` over stronger tactical moves whose endgames hit `EG_NODE_LIMIT`!
   - **Action:** **REJECT `bag12_minimax_select` and `bag12_interval_bnb` for online `32k` play.** Keep Certified Interval BnB strictly as an opt-in **deep-analysis proof-certificate engine** (where `soundness_violations == 0` and high escalation budgets `256k–2M` deliver 100% mathematical WDL proof certificates for iconic Nigel/expert positions).
2. **`retry_only` dominates online `bag 1–2` (`32k`), while `retry_no_trunc` dominates online `bag 3..14` (`8k`):**
   - At `32k` (`bag 1–2`), `retry_only` achieves **`0.00 bps`** on all `109` proven-ref turns (`0` misses) and the lowest ALL regret (`83.48 bps`).
   - Combined with `r13-no-trunc-fw-val` Bank B (`bag 3..14` at `8k`, where `retry_no_trunc` cut world flips by **`-31.4%`** and was **`1.36×` faster**), the clean online exactness upgrade is `late_eg_retry=True` everywhere + `late_eg_no_trunc_fw` at `bag 3..14` (`8k`) while keeping `no_trunc_fw=False` at `bag 1–2` (`32k`).
