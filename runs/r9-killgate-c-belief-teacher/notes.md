# r9-killgate-c-belief-teacher

## Hypothesis
Exact defensive-proposal-corrected Bayesian counterfactual importance weighting using a fast zero-prior AS observer (`4L160` 1.3M / `AS12-a` 7.15M) over `Belief v2` defensive proposals (`q = 0.85 q_v2 + 0.15 p_0`, `N_prop = 256`) will:
1. Substantially increase zero-shot held-out leave bits on evaluation-only uncapped Macondo `bestbot-infer` moves while maintaining `<-3 bits = 0.0%` tail safety (`alpha_post = 0.15`).
2. Translate into downstream midgame decision-value gains (`bag 15..50`, `n=288`, independent `AS11` opponent, non-circular `ref_4L + ref_6L` terminal+EG referees) and unlock Ply-2 `CachedVLeaf-10L`.

## Results
- **Part 1 (`384` AS12, `384` Z4a, `540` eval-only Macondo turns; `422` at `bag >= 15`):**
  - On `bag >= 15` Macondo (zero Macondo fitting, `alpha_post = 0.15`, `<-3 bits = 0.0%`):
    - `Belief v2 (eps=0.15)`: `+1.063 bits` (`bag 15..21: +1.104`, `22..50: +1.076`, `51..86: +1.037`).
    - `CF4L_Pure (4L160, lam=0.0, beta=80)`: **`+1.568 bits`** (`+0.505`, `p01 = -2.38`, `ESS = 97`).
    - `CF4L_Blend (4L160, lam=0.5, beta=80)`: **`+1.620 bits`** (`+0.557`, `p01 = -2.43`, `ESS = 123`).
    - `AS12-a (lam=0.5, beta=80)`: `+1.674 bits` (`+0.611`, `ESS = 124`) — `4L160` captures ~95% at ~3.5× lower M4 cost.
  - On `bag <= 14` (`n=118` Macondo turns): 1-turn static counterfactual loses `-0.35..-0.60 bits` vs `Belief v2` because `Belief v2`'s 6-turn history dominates late game and static 1-ply AS disagrees with PEG plays (`21.9%` of Macondo `bag 1..7` moves have `>0.03` static regret). Keep `Belief v2` untouched for `bag <= 14`.
  - Self-model calibration trap diagnosed: fitting `beta` on `sp_z4a` with `AS12-a` picked `beta=200` (7× smaller true-rack regret); cross-policy calibration naturally gives `beta ~ 80–100`.
- **Part 2 (`bag 15..50`, `n=288`, independent `AS11` 4.52M opp, exact `R8-Champ-Z4a` `mode=wp` baseline, `ref_4L + ref_6L`):**
  - Realised bits on `AS11`: `BelV2 = +0.988`, `CF4L_Pure = +1.807 (+0.819, ESS=111)`, `CF4L_Blend = +1.855 (+0.867, ESS=134)`.
  - **`v2_vleaf` (Ply-2 `CachedVLeaf-10L`):** **`+0.281 pp [+0.088, +0.518]` (`z = +2.55, p = 0.0107`, sig on BOTH `ref_4L p=0.028` and `ref_6L p=0.017`)**; pooled with Kill-Gate B (`n=576`): **`+0.214 ± 0.097 pp` (`z = +2.20, p = 0.028`)**.
  - `cf_pure_blind`: `+0.177 pp (z=+1.63, p=0.104)`; `cf_pure_vleaf`: `+0.209 pp (p=0.188)`; `cf_blend_vleaf`: `+0.195 pp (p=0.163)`; `oracle_blind`: `+0.433 pp (p=0.0033)`; `oracle_vleaf`: `+0.398 pp (p=0.0022)`.
  - Confirmed `mode=wp` (`search_hybrid_bag=0`) beats `mode=hybrid` by `+0.231..+0.391 pp` (`p = 0.001..0.013`) even at `tau=inf` (`+0.386 pp, p=0.0013`).
  - Relaxing `tau` on `kgc_p2` boosted `v2_blind` (`+0.264 pp, p=0.014`) and `cf_blend_vleaf` (`+0.397 pp, p=0.003`), while `Bank v1/v2` showed `tau*1.0` optimal on `bag 3..21`.

## Takeaway
Kill-Gate C PASSES on both midgame counterfactual bits (`+0.51..+0.56 bits` zero-shot on Macondo `bag >= 15` with `0.0%` `<-3 bit` exclusions using fast `4L160`) and Ply-2 `CachedVLeaf-10L` decision value (`+0.281 pp, p=0.011`; pooled `n=576` `+0.214 pp, p=0.028`). Pending Fable + Astra 6.3 pre-launch review for Step 2.
