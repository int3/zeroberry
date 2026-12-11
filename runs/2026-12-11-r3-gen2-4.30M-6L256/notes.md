# 2026-12-11-r3-gen2-4.30M-6L256 (Rung 3 Gen 2 — 4.30M 6L d=256)

## Hypothesis
Warm-starting our `4.30M` (`6L d=256`) Gen-1 checkpoint (`r3-03`, `52.22% / +4.24`) on the identical `120,000` Gen-2 CRN states (bringing cumulative CRN exposure to `220k` states + `8.7M` replay samples) tests whether larger model capacity compounds cleanly across generations and pulls ahead of `1.78M`.

## Result (`VAL_SEED=100,000`, 10,000 paired seeds = 20,000 games, single forward pass)
- **vs. Classic HastyBot:** **`53.19% ± 0.55%`** (`[52.64%, 53.74%]`, `+11.3σ`), **`+5.18 ± 0.95` pts** (`[+4.23, +6.13]`, `+10.7σ`), **`436.13`** vs `430.95`, `124.9 games/s`, `exch=1.74%`, **`bingo=17.13%`** (all-time highs for WR vs HastyBot, own score, and bingo rate!).
- **vs. Gen-2 `1.78M` (10k head-to-head):** `49.54% ± 0.54%`, `-0.59 ± 0.88` pts (dead heat within `1.3σ`).
- **vs. Greedy:** **`69.92% ± 0.56%`**, **`+46.30 ± 1.02` pts** (`443.94` vs `397.64`).

## Mechanism / 8×H100 Verdict
- Unlike Rung 1 (where `4.30M` regressed `-0.98 pp` on noisy MC labels), under CRN distillation `4.30M` compounded cleanly (`+0.97 pp` WR / `+0.94 pts` spread over Gen 1 `r3-03`) to hit our highest own score (`436.13`) and bingo rate (`17.13%`).
- However, at `120k` CRN states it is **statistically tied** with `1.78M` (`53.19% / +5.18` vs `52.98% / +5.65`; head-to-head `49.54% / -0.59 ± 0.88`, `-1.3σ`) while `14%` slower (`124.9` vs `144.4 g/s`). Verdict for 8×H100: scale capacity **only alongside larger CRN datasets** — pilot `4.30M` on `1M–2M` H100 states first before jumping to `8L d=384` (`14M`). Single training seed (`3102`); `ckpt_best` picked at `step 3,510` (500-pair VAL subset).
