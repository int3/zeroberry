# r16-source-lofo-beta-gate

## Hypothesis
Fable + Astra 6.3 strictly zero-prior (`seed >= 7.8M`) Leave-One-Family-Out (LOFO) calibration gate for bag-aware `beta` priors (`unif8`, `global`, `phase2` with profile-likelihood cut, `smooth_bag`, `bin4`) fit with zero-ridge EM/MLE on 4 zero-prior self-play families (`sp_as10`, `sp_as4`, `sp_vocab`, `sp_late_search`), followed by a SINGLE OOD look on 128 fresh unseen Macondo games (`macondo_fresh_dev`) and repaired both-seat `human_dev_repaired` (`58g`, `531` turns; `69` `human_sealed_test` untouched).

## Result
- **Zero-prior LOFO (4 self-play families):** `bin4 @ eps=0.225` won (`minimax = +1.2432` vs `unif8 +1.1701`); `phase2` independently picked `cut = 15` via profile likelihood on `seed >= 7.8M` self-play.
- **Zero-ridge EM zeroed out `beta <= 2` (`0.0000`):** Even `sp_vocab` (25% random pick among top-18 `AS-10L`) kept gaps small enough that zero-ridge EM put `0.0000` weight on `beta = 0.5, 1.0, 2.0`.
- **Single OOD Look — `macondo_fresh_dev` (`128` unseen games, `1,079` turns, vs shipped `unif8 @ 0.2585`):**
  - `smooth_bag (0.225)`: **`+0.2517 [+0.2050, +0.3036]`** (`+1.469 vs +1.217`; `bag >= 15: +0.303`, `bag <= 14: +0.058`, `miss = 0.93%` vs `0.09%`).
  - `bin4 (0.225)`: **`+0.2367 [+0.1906, +0.2868]`** (`miss = 0.74%`).
- **Single OOD Look — `human_dev_repaired` (`58` games, `531` turns, vs shipped `unif8 @ 0.2585`):**
  - **FAILS pre-registered human safety gate:** ALL 4 fitted priors (`global`, `phase2`, `smooth_bag`, `bin4`) give **zero mean gain (`+0.0003` to `+0.0158b`, CIs spanning `[-0.08, +0.09]`)**, **regress on late-game humans (`bag <= 14`: `-0.082` to `-0.115b`)**, AND **quadruple human total-miss rate from `1.32%` to `5.08%–6.97%` (`d = [+2.1%, +8.0%]`)**!

## Diagnosed Cause & Verdict
Zero-ridge fitting on strong self-play bots sets `beta = 0.5, 1, 2` to literally `0.0000`, breaking automatic per-turn backoff whenever a human makes an off-`Q` move. **DO NOT unseal `human_sealed_test` for this candidate!** While `smooth_bag` genuinely gains `+0.252b` on Macondo, it fails human tail safety (`4–5×` more total misses). Shipped `v1.3` (`unif8 @ 0.2585`) remains the cleanest, safest generalist belief prior until/unless a bot-vs-human backoff mechanism preserves `<1.5%` human miss rate.
