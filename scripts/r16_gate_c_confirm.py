#!/usr/bin/env python3
"""Rung 16 — Gate C One-Shot Confirmation of Locked Zero-Prior Winner `C1_linear_sp`.

Evaluates locked `C1_linear_sp` (and `C0_static_sp` / `GateB_B1_sp` diagnostics) on:
  1. BRAND-NEW NEVER-SEEN Macondo 256g (`phase1a_traces.jsonl[768:1024]` — 100% disjoint from 0..768!)
  2. `human_dev_repaired` (58g/531t, report-only; 69 `human_sealed_test` remain 100% SEALED!)
  3. `ALLETEN` Ply 22 exact marginals (`U = 1,201`) + exact `bag == 0` (`R = 2,048` paired worlds).
"""

from __future__ import annotations

import json, math, multiprocessing as mp, sys, time
from pathlib import Path
from typing import Any
import numpy as np, torch

sys.path.insert(0, "scripts")
import r14_belief_gate2b_diagnostics as g2b
import r16_gate_b_confirm as gbc
import r16_gate_b_zeroprior as gb
from r14_verify_iconic_nigel_qfull import _worker as _alleten_eg_worker
from r16_crab2_prior_lik_diag import _lse
from zeroberry._lib import ALPHABET_SIZE
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload
from zeroberry.macondo_bridge import csr_move_to_siu
from zeroberry.manifest import load_release_defaults
from zeroberry.models.belief import NeuralRackBeliefPolicy, _match_placement_in_csr
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.rack_infer import DEFAULT_LOGIT_Q_DEFENSIVE_EPS, compute_lagged_neural_log_prior_ratios

EPS_V13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)


def main() -> int:
    t0 = time.time()
    out_dir = Path("runs/r16-gate-c-confirm"); out_dir.mkdir(parents=True, exist_ok=True)
    gc_rep = json.loads(Path("runs/r16-gate-c-valuation-diversity/report.json").read_text())
    locked = {
        "C1_linear_sp": ("sp", gc_rep["full_locked"]["C1_linear_sp"]),
        "C0_static_sp": ("sp", gc_rep["full_locked"]["C0_static_sp"]),
        "C3_linear_sp_lv": ("sp_lv", gc_rep["full_locked"]["C3_linear_sp_lv"]),
        "GateB_B1_sp": ("sp", gbc.LOCKED_MODELS["B1_linear_sp"][1]),
    }

    # 1. Load 256 BRAND-NEW never-seen Macondo games (`768..1024`)
    all_tr = []
    with open("artifacts/r13/phase1a_traces.jsonl") as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                all_tr.append({"gid": f"mac_gc_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
    mac_new = all_tr[768:1024]
    assert len(mac_new) == 256, f"Expected 256 new Macondo games, got {len(mac_new)}"

    # 2. Load 58 repaired human_dev games (STRICTLY excluding 69 human_sealed_test!)
    hum_sealed = set(json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())["human_sealed_test_files"])
    assert len(hum_sealed) == 69
    hum_dev = [
        str(p) for p in sorted(Path("artifacts/tmp/elbbarcs/rawdata/gcg").glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]

    print(f"Confirming locked Gate C `C1_linear_sp` on 256 BRAND-NEW Macondo games (768..1024) + {len(hum_dev)} human_dev (69 sealed UNTOUCHED)...", flush=True)
    ctx_mp = mp.get_context("spawn")
    w_all = [
        (g, "artifacts/weights/v1.3/nwl23", 128, [("macondo_brandnew_256g", mac_new[g::8]), ("human_dev_repaired", hum_dev[g::8])])
        for g in range(8)
    ]
    with ctx_mp.Pool(8) as pool:
        all_res = pool.map(gbc._worker, w_all)
    mac_games, hum_games = [], []
    for r in all_res:
        for pop, gs in r:
            if pop == "macondo_brandnew_256g":
                mac_games.extend(gs)
            else:
                hum_games.extend(gs)

    rep: dict[str, Any] = {"locked_models": locked, "eval": {}}
    for pname, games in [("macondo_brandnew_768_1024", mac_games), ("human_dev_repaired_report_only", hum_games)]:
        print(f"\n=== {pname} ({len(games)} games, {sum(len(g['turns']) for g in games)} turns) ===", flush=True)
        rep["eval"][pname] = {}
        for filt in ("all", "le14", "ge15"):
            print(f"  [{filt}]", flush=True)
            rep["eval"][pname][filt] = {}
            for mname, (basis, params) in locked.items():
                st = gb._paired_game_stats(games, basis, params, None, None, filt)
                rep["eval"][pname][filt][mname] = st
                print(f"    {mname:16s}: mean={st['mean']:+.4f} vs v1.3={st['base_mean']:+.4f} | delta={st['delta']:+.4f} ± {st['se']:.4f} {st['ci95']} | CVaR5={st['cvar5']:+.3f} (v1.3 {st['cvar5_base']:+.3f})", flush=True)

    # 3. ALLETEN Ply 22 exact marginals + exact bag==0 (R=2048) for C1_linear_sp!
    rel = load_release_defaults("artifacts/weights/v1.3/nwl23", preset="search")
    all_lines = Path("web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    p22 = all_lines[: all_lines.index([l for l in all_lines if "ALLETEN -EELLT" in l][0])]
    p20 = all_lines[: all_lines.index([l for l in all_lines if "O11 FUN" in l][0])]
    pub_22 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p22), "ALLETEN"), hist_len=12)
    pub_20 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p20), "FUNATEN"), hist_len=12)
    device = "cuda:0"; ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb = v5_pol.model.log_comb_table.detach().cpu().float(); rng = np.random.default_rng(42)
    with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_a, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_p, VecGameEnv(ctx, batch_size=512, num_threads=2) as work_vec:
        vec_a.load_cgp(pub_20.current_cgp, slot=0, turn_number=pub_20.turn_number); obs_20, _ = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        vec_p.load_cgp(pub_20.prev_opp_cgp, slot=0, turn_number=pub_20.prev_opp_turn_number); vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        v5_p20 = {}; v5_pol.infer(obs_20, vec_p, pub_20.prev_opp_board_tiles, pub_20.last_public_opp_move, int(pub_20.last_opp_score), pub_20.opp_hist_array, rng, out_params=v5_p20)
        prev_v5 = {"pi_logits": v5_p20["pi_logits"].detach().cpu().float().unsqueeze(0), "f_logits": (v5_p20["f_keep"].detach().cpu().float() * float(v5_p20["eff_scale"])).unsqueeze(0), "k_keep": int(v5_p20["k_keep"]), "u_after": obs_20.unseen_counts[0].copy(), "eps": float(v5_pol.defensive_eps)}
        vec_a.load_cgp(pub_22.current_cgp, slot=0, turn_number=pub_22.turn_number); obs_22, csr_22 = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        vec_p.load_cgp(pub_22.prev_opp_cgp, slot=0, turn_number=pub_22.prev_opp_turn_number); vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        unseen = obs_22.unseen_counts[0].copy()
        uniq_lvs = g2b._enumerate_multiset_leaves(unseen, 6); log_p0 = g2b._log_p0_leaves(uniq_lvs, unseen, 6); p0 = np.exp(log_p0); p0 /= p0.sum()
        U = uniq_lvs.shape[0]; placed = pub_22.last_public_opp_move.placed_counts.astype(np.uint8); racks = uniq_lvs + placed[None, :]
        log_jac = g2b._log_rack_leave_jacobian(uniq_lvs, placed)
        log_v5_lag = compute_lagged_neural_log_prior_ratios(prev_v5, unseen.astype(np.int64) + placed.astype(np.int64), racks, log_comb)
        lp_sp = np.full((8, U), -1e9, dtype=np.float64)
        for st in range(0, U, 512):
            en = min(st + 512, U); nu = en - st
            src = np.full((512,), -1, dtype=np.int32); src[:nu] = 0; rp = np.zeros((512, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = racks[st:en]
            oi, ci = work_vec.fork_set_mover_rack_csr(vec_p, src, rp, sort_by_equity=False, sort_moves=False)
            with torch.inference_mode(): _, _, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(oi, ci, np.arange(512, dtype=np.int32))
            q_sp = q_sp_t.cpu().numpy().astype(np.float64); offs = ci.move_offsets
            for i in range(nu):
                lo, hi = int(offs[i]), int(offs[i + 1]); ml = _match_placement_in_csr(ci, lo, hi, pub_22.last_public_opp_move)
                s = q_sp[lo:hi]; bs = float(s.max()); ds = s - bs; ads = float(s[ml]) - bs
                lp_sp[:, st + i] = gb.BETA_SP * ads - np.log(np.sum(np.exp(np.clip(gb.BETA_SP[:, None] * ds[None, :], -700.0, 0.0)), axis=1))
        base = log_p0 + log_jac + log_v5_lag
        B = np.zeros((9, U), dtype=np.float64); B[0] = p0
        for k in range(8):
            lk = base + lp_sp[k]; B[k + 1] = np.exp(lk - float(_lse(lk, axis=0)))
        x = float(pub_22.last_public_opp_move.bag_before) / 86.0
        p_c1 = locked["C1_linear_sp"][1]
        w_c1 = (1.0 - x) * np.asarray(p_c1["w0"]) + x * np.asarray(p_c1["w1"])
        probs = w_c1 @ B; probs /= probs.sum()
        eirstu = rack_str_to_counts("EIRSTU"); ti = int(np.flatnonzero(np.all(uniq_lvs == eirstu[None, :], axis=1))[0])
        has_S = uniq_lvs[:, 19] > 0; has_E = uniq_lvs[:, 5] > 0; has_ERS = has_S & has_E & (uniq_lvs[:, 18] > 0)
        am = {"P_S": round(100.0 * float(probs[has_S].sum()), 1), "P_E": round(100.0 * float(probs[has_E].sum()), 1),
              "P_ERS": round(100.0 * float(probs[has_ERS].sum()), 1), "EIRSTU_pct": round(100.0 * float(probs[ti]), 2),
              "EIRSTU_bits": round(math.log2(float(probs[ti] / p0[ti])), 3)}
        print(f"\n=== ALLETEN Ply 22 Marginals (C1_linear_sp) ===\n  P(S)={am['P_S']}% P(E)={am['P_E']}% P(ERS)={am['P_ERS']}% EIRSTU={am['EIRSTU_pct']}% ({am['EIRSTU_bits']:+.3f}b)", flush=True)
        cands_siu = ["B6.ALLEE", "B6.ANELE", "ex.AEELLNT", "ex.EELLNT", "ex.EELLT", "ex.ELLT", "8K.(YE)NTE"]
        lo, hi = int(csr_22.move_offsets[0]), int(csr_22.move_offsets[1])
        siu_to_ml = {csr_move_to_siu(obs_22.board_tiles[0].reshape(15, 15), obs_22.board_is_blank[0].reshape(15, 15), csr_22, lo + k): k for k in range(hi - lo)}
        cands_ml = [siu_to_ml[s] for s in cands_siu]
    v5_pol.close(); ctx.close()

    R = 2048; leaves_s = uniq_lvs[rng.choice(U, size=R, replace=True, p=probs)]
    tq, rq = ctx_mp.Queue(), ctx_mp.Queue(); procs = []
    for wi, g in enumerate(range(8)):
        pr = ctx_mp.Process(target=_alleten_eg_worker, args=(wi, g, "artifacts/weights/v1.3/nwl23", pub_22.current_cgp, pub_22.turn_number, cands_ml, 64000, tq, rq))
        pr.start(); procs.append(pr)
    chunks = []
    for cid, s0 in enumerate(range(0, R, 64)):
        s1 = min(s0 + 64, R); chunks.append((cid, s0, s1))
        tq.put({"tag": "C1_linear_sp", "chunk_id": cid, "opp_leaves": leaves_s[s0:s1], "seeds": np.arange(600000 + s0, 600000 + s1, dtype=np.uint64)})
    for _ in procs: tq.put(None)
    wp_mat = np.zeros((R, len(cands_ml)), dtype=np.float64)
    for _ in chunks:
        res = rq.get(); assert res["kind"] == "done", res
        _, s0, s1 = chunks[res["chunk_id"]]; wp_mat[s0:s1, :] = res["wp"].T
    for pr in procs: pr.join()
    means = wp_mat.mean(axis=0); order = np.argsort(-means); b0 = order[0]
    eg_rows = []
    print(f"\n=== ALLETEN Ply 22 (C1_linear_sp, R={R}, exact bag==0) ===", flush=True)
    for rk, ci in enumerate(order):
        diff = wp_mat[:, ci] - wp_mat[:, b0]; se = diff.std(ddof=1) / math.sqrt(R); z = diff.mean() / se if se > 0 else 0.0
        print(f"  #{rk+1} {cands_siu[ci]:12s}: {100*means[ci]:5.2f}% (d={100*diff.mean():+5.2f}%, z={z:+5.2f})", flush=True)
        eg_rows.append({"rank": rk + 1, "move": cands_siu[ci], "wp": round(100.0 * float(means[ci]), 2), "delta": round(100.0 * float(diff.mean()), 2), "z": round(float(z), 2)})

    rep["alleten_marginals"] = am
    rep["alleten_exact_eg"] = eg_rows
    rep["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2))
    print(f"\nSaved Gate C confirmation report to {out_dir / 'report.json'} ({rep['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
