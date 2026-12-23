# r13-zero-train-audits — Zero-Training Root-Cause Audits 1–3 (`VAL offset 80000`)

**Script:** `scripts/r13_zero_train_audits.py` (`973.5s` on 8×H100; note: `audit1b` had a BnB partial-WP bug that was later fixed and superseded by `runs/r14-bag12-completeness-early-exit/`).

## Key Findings
1. **Audit 1a (Remaining `bag 1–2` flips after `late_eg_retry=True`):**
   - `80249` (`0.317` gap → `0.000`) and `80273` (`0.227` gap → `0.000`) were 100% resolved by `late_eg_retry=True`.
   - Remaining gaps decomposed into 3 distinct causes:
     - **Truncated `first_win` fallback hallucination** (`80508`: `1G.U(P)` vs `D3.SU(R)IMI`, `2344 bps`; `80244`: `562 bps`) → led directly to `late_eg_no_trunc_fw` (`r13-no-trunc-fw-val`) and Certified Interval BnB (`Workstream 1e`).
     - **Candidate-cap truncation** (`80263`: `bag=2`, Macondo's `4J.FORG(O)` ranked `#49` outside `bag2_m=28`, `1605 bps`) → measured systematically in `r14-bag12-completeness-early-exit`.
     - **Early exit at `prior >= 0.99`** (`80095`: `O7.PINITE` `0.924` vs `N11.I(T)` `1.000`, `763 bps`) → audited across all 266 decided turns in `r14-bag12-completeness-early-exit`.
2. **Audit 2 (`bag 3..14` search vs `AS` prior):** Search beat `AS-1` by `+7.9 ± 11.4 bps` (`n=128`), confirming late search adds modest positive value once exact EG bugs are fixed.
3. **Audit 3 (`crn_sim.py` Gen-12 late-game label contamination, `n=256` states across `bag 1..14`):**
   - `10.55%` top-1 WP flip rate (`15.23%` spread flip rate), `mean_wp_rmse = 0.0124`, `old_label_regret = 28.1 ± 13.3 bps` (`95% CI [+1.9, +54.2]`).
   - Largest impact in `bag 3–7` (`39.1 ± 30.1 bps`) and `bag 8–14` (`19.5 ± 10.2 bps`).
