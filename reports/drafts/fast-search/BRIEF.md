# Report 02 Brief — Making Neural Search Fast on Consumer Hardware (`reports/fast-search/`)

- **Status:** Draft (`"published": false` in `reports/manifest.json`)
- **Scope (First Draft):** Covers the performance & systems hillclimb across Rungs 8–10 and Apple Silicon M4 Mac Mini optimization (ready to fold in Rungs 11–12 later if relevant).
- **Target Audience:** Smart Hacker News engineers and ML/systems practitioners.
- **Core Story:** How we cut Zeroberry's full-search latency on a $599 base Apple M4 Mac Mini from **65.5 s mean / 87.3 s median** down to **7.66 s mean / 5.74 s median** (**8.6× mean / 15.2× median**; **10.8×** on the 12-turn profiled game) with **zero strength loss** (`51.57% ± 0.81%` at `inferbudget=200` and `51.32% ± 0.83%` at `inferbudget=1000` over 8,192 test games each; 8/8 byte-identical native M4 games across hardware optimizations).
- **Editorial Discipline:** Follow `reports/AGENTS.md` strictly — transferable systems/ML takeaways, zero laundry lists, zero internal codenames (`Rung 8/9/10`, `R8-Champ-Z4a`, `Z2_astra`, `M2_frozen`, `Q11-S`, `AS12-10L`), crisp 2–4 sentence sidenotes, honest hardware/eval disclosures.
