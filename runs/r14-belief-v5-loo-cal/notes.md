# r14-belief-v5-loo-cal — Rotated 6-Fold LOO + OOD `vocab_gap` Calibration for `Belief v5`

**Script:** `scripts/r14_eval_belief_v5_loo.py` (`54s` on GPU 4, `72,000` 6-family val + `12,000` held-out OOD `vocab_gap_lapse` turns, strictly disjoint seeds `800k..999k` and `7.1M+`).
**Training Recipe (`Belief v5`):** Identical 3.8M `v2` architecture (`use_unif_component=True`, `n_mix=4`, `hist_len=12`, `cf_dim=6`), identical `960k` sample budget across 6 equal-turn strictly zero-prior families (`greedy`, `q_2l128`, `q_3l160`, `q_18m`, `as_4l160`, `as_10l` with `top_k=48`), true unweighted joint per-sample NLL (`--exch-per-sample-norm`, `--dropout 0.0`, `--aux-pres-weight 0.0`, `--head-init-std 0.01`), 4-epoch cosine schedule, final EMA (`ckpt_final.pt`).

## Rotated LOO Held-Out Family Results (each family scored by the fold trained WITHOUT it!)
- `raw (1.0, 0.0)`: `greedy -0.124`, `q_2l128 +0.692`, `q_3l160 +0.683`, `q_18m +0.696`, `as_4l160 +0.722`, `as_10l +0.701`, **`vocab_gap +0.044` (`cvar5 -2.36`)** (vs shipped `v2_raw`: `vocab_gap -3.363`, `greedy -2.268`, `Q -0.48`!).
- Continuous minimax optimum (single pre-registered scalar `worst_fam_mean`): **`logit_scale = 0.4614, defensive_eps = 0.1102`** (`worst_fam = +0.1108`, `cvar5 = -1.30`).
- Full 6-family `ep4-s1/s2` final EMA (`raw, eps=0.0`): `+0.6375` across all 7 families (`as_4l160 +0.775`, `as_10l +0.744`, `greedy +0.673`, `vocab_gap +0.041`); with `eps=0.1102` locked for final sealed test (`runs/r14-belief-final-sealed-test/`).
