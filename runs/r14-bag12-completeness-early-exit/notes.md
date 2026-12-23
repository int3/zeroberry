# r14-bag12-completeness-early-exit — `bag 1–2` Candidate-Cap Cost–Regret Curve & `early_exit` Audit

**Script:** `scripts/r14_bag12_completeness_and_early_exit.py`
**Config:** `late_eg_retry=True, late_eg_no_trunc_fw=True`, adjudicated cleanly against `256k, bnb=False` on `VAL offset 80000` (fresh unsampled split for Part A; all 512 pairs for Part B).

## Part A — Candidate-Cap Cost–Regret Curve
- **`bag == 1` (`58` fresh non-decided turns):**
  - `m24`: `5.14 s` mean, `191.7 ± 145.2 bps` (`3` turns `> 100 bps`)
  - `m48` (current): `8.14 s` mean, `152.4 ± 140.5 bps` (`2` turns `> 100 bps`)
  - **`m72`**: **`10.78 s` mean (`+32%`), `0.00 bps` (`0` turns `> 100 bps`)**
  - `m96`: `13.10 s` mean, `0.00 bps` (`0` turns `> 100 bps`)
  - `m144 / m256`: `17.0 / 25.3 s`, `6.71 ± 6.71 bps` (`1` unproven-world hallucination — confirming Certified Interval BnB is required before widening caps!).
- **`bag == 2` (`45` fresh non-decided turns):**
  - `m28` (current): `27.20 s` mean, **`141.3 ± 57.1 bps` (`95% CI [+29.4, +253.1]`, `7` turns `> 100 bps`)**
  - **`m28_tp4`** (top-4 AS per `tiles_played` bucket): `29.21 s` (`+7%`), `112.0 ± 53.2 bps` (`5` turns `> 100 bps`)
  - `m48`: `41.18 s`, `83.1 ± 43.8 bps` (`4` turns `> 100 bps`)
  - `m96`: `70.55 s`, **`22.5 ± 20.9 bps`** (`1` turn `> 100 bps`).

## Part B — Exhaustive `bag 1–2` `early_exit` Audit (`266` turns across all `512` pairs)
- **Overall (`266` turns):** **`30.4 ± 11.4 bps` (`95% CI [+8.1, +52.7]`)**, `10` turns `> 100 bps`, max `+1,841 bps`.
- **`bag1_ge99` (`88` turns):** `23.9 ± 21.1 bps`, `3.87 s` mean (`2.60 s` p50), caught `pair=80408` (`L1.XENI(C) 0.816 → K3.IX(N)Ay 1.000`, `+1,841 bps`) and `pair=80286` (`+264 bps`). Note: testing candidate `#0` alone first (`8` worlds) would prove true `1.000` wins in ~`150 ms`!
- **`bag2_ge99` (`67` turns):** `1.1 ± 1.1 bps` (`0` turns `> 100 bps`) — nearly lossless.
- **`bag1_le01` (`73` turns) & `bag2_le01` (`38` turns):** **`24.9 ± 18.5 bps`** and **`107.7 ± 50.8 bps` (`95% CI [+8.1, +207.2]`, `6/38` turns `> 100 bps`)**! Every single large miss (`+1,508`, `+1,224`, `+1,111`, `+593`, `+417`, `+389 bps`) is a classic **1-tile stick/swindle play** when trailing (`3L.(T)E`, `J4.(DE)B`, `10F.(PEH)S`, `12K.G(IF)`) where `AS` rated the best play `<= 0.01` and skipped exact PEG — directly analogous to Nigel's `L10 NOG` / `11L NU` saves!
