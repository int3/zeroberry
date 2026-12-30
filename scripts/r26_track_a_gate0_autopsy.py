#!/usr/bin/env python3
"""Rung 26 Track A — Gate 0 Parity, L=4..9 Knee Curve, 4-Hypothesis Outlier Autopsy & H100 Benchmark.

Strictly disjoint VAL split (`VAL_SEED + 460_000`, zero overlap with VAL_SEED + 1000 or prior banks).
Directly tests Fable & Astra 6.3's pre-promotion checklist for Zeroberry-AS Static-All-KV:
  1. Parity progression: Dense -> sparse_last -> static L9 (streamed & fused) -> L7 -> L6, FP32 & BF16, eager & compiled.
  2. Full L=4..9 error curve across as_a, as_b, as_c, and ENS3 (verify structural knee at L=6).
  3. 4-hypothesis autopsy of top-50 outliers per member:
       - H1: Precision ({dense, static} x {fp32, bf16})
       - H2: Stale active-35 K/V vs frozen 218 board K/V (`live_active` mode)
       - H3: Max untouched-square L6->L9 drift & cosine similarity (incl. missing `as_b` cosine)
       - H4: Move-type (placement / exchange / pass) & bag-size breakdown
  4. H100 BF16 throughput & peak VRAM benchmark across B in {18, 64, 128, 256, 512, 768} (eager & compiled).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from zeroberry._lib import Policy  # noqa: E402
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroberryASNet  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402

WDIR = ROOT / "artifacts/weights/v1.6/nwl23"


def _load_as_model(path: Path, device: str) -> ZeroberryASNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = AfterstateModelConfig.from_dict(ck["model_config"])
    m = ZeroberryASNet(cfg).to(device)
    m.load_state_dict(ck["model_state_dict"], strict=True)
    m.eval()
    return m


def _harvest_batches(ctx: GameContext, q_pol: NeuralQPolicy, n_pairs: int = 32, seed_offset: int = 460000) -> list[dict[str, Any]]:
    """Harvest real game candidate batches across all phases on fresh disjoint VAL seeds."""
    vec = VecGameEnv(ctx, batch_size=1, num_threads=2)
    pool = AfterstatePool(ctx, num_threads=4)
    samples: list[dict[str, Any]] = []
    for p_idx in range(n_pairs):
        seed = VAL_SEED + seed_offset + p_idx
        vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        ply = 0
        while not bool(obs.game_over[0]):
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            n_leg = hi - lo
            bag = int(obs.bag_size[0])
            if n_leg >= 2:
                rank_full, _, _ = q_pol.score_all_moves(obs, csr, np.array([True]))
                q_s = rank_full[lo:hi]  # [n_leg]
                K = min(18, n_leg)
                cands = np.argsort(-q_s)[:K].astype(np.int32)
                flat_idx = lo + cands
                parent_ci = np.zeros(K, dtype=np.int32)
                as_view = pool.compute(
                    pre_board_tiles=obs.board_tiles[:1].reshape(1, 225),
                    pre_board_is_blank=obs.board_is_blank[:1].reshape(1, 225),
                    parent_idx=parent_ci,
                    move_type=csr.move_type[flat_idx],
                    row=csr.row[flat_idx],
                    col=csr.col[flat_idx],
                    direction=csr.dir[flat_idx],
                    tiles_length=csr.tiles_length[flat_idx],
                    tiles=csr.tiles[flat_idx],
                    tile_is_blank=csr.tile_is_blank[flat_idx],
                    copy_output=True,
                )
                mt_arr = csr.move_type[flat_idx].copy()
                lv_arr = csr.leave_counts[flat_idx].copy()
                unseen_after = np.repeat(obs.unseen_counts[:1], K, axis=0)
                exch_m = mt_arr == 1
                if np.any(exch_m):
                    ret = obs.my_rack[0].astype(np.int16)[None, :] - lv_arr[exch_m].astype(np.int16)
                    unseen_after[exch_m] = np.clip(unseen_after[exch_m].astype(np.int16) + ret, 0, 255).astype(np.uint8)
                batch = {
                    "board_tiles": torch.from_numpy(as_view.board_tiles.copy()),
                    "board_is_blank": torch.from_numpy(as_view.board_is_blank.copy()),
                    "cross_sets": torch.from_numpy(as_view.cross_sets.astype(np.int32, copy=True)),
                    "cross_scores": torch.from_numpy(as_view.cross_scores.copy()),
                    "anchors": torch.from_numpy(as_view.anchors.copy()),
                    "newly_placed": torch.from_numpy(as_view.newly_placed.copy()),
                    "leave_counts": torch.from_numpy(lv_arr),
                    "unseen_counts": torch.from_numpy(unseen_after),
                    "pre_scalars": torch.from_numpy(np.repeat(obs.scalars[:1, :6], K, axis=0).copy()),
                    "move_type": torch.from_numpy(mt_arr),
                    "move_score": torch.from_numpy(csr.score[flat_idx].copy()),
                    "tiles_played": torch.from_numpy(csr.tiles_played[flat_idx].copy()),
                    "is_bingo": torch.from_numpy(csr.is_bingo[flat_idx].copy()),
                }
                samples.append({
                    "pair_idx": p_idx,
                    "ply": ply,
                    "bag": bag,
                    "K": K,
                    "batch": batch,
                })
                chosen = int(cands[0])
            else:
                chosen = 0
            obs, csr = vec.step_obs_gen_csr(
                np.array([chosen], dtype=np.int32), auto_reply_policy=Policy.NONE,
                sort_by_equity=False, sort_moves=False,
            )
            ply += 1
    pool.close()
    return samples


def _eval_samples(
    model: ZeroberryASNet,
    samples: list[dict[str, Any]],
    device: str,
    dtype: torch.dtype,
    sparse_last_block: bool | None = None,
    static_kv_cutoff: int | None = None,
    static_kv_mode: str = "streamed",
) -> tuple[np.ndarray, np.ndarray]:
    """Return concatenated (wp [M], spread [M]) across all harvested candidates."""
    model.set_static_kv(static_kv_cutoff, mode=static_kv_mode)
    wps, sps = [], []
    with torch.no_grad():
        for s in samples:
            b = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in s["batch"].items()}
            with torch.amp.autocast(device_type="cuda", dtype=dtype, enabled=(dtype != torch.float32)):
                wdl, sp, _ = model(
                    board_tiles=b["board_tiles"],
                    board_is_blank=b["board_is_blank"],
                    cross_sets=b["cross_sets"],
                    cross_scores=b["cross_scores"],
                    anchors=b["anchors"],
                    newly_placed=b["newly_placed"],
                    leave_counts=b["leave_counts"],
                    unseen_counts=b["unseen_counts"],
                    pre_scalars=b["pre_scalars"],
                    move_type=b["move_type"],
                    move_score=b["move_score"],
                    tiles_played=b["tiles_played"],
                    is_bingo=b["is_bingo"],
                    sparse_last_block=sparse_last_block,
                )
            p = torch.softmax(wdl.float(), dim=-1)
            wp = (p[:, 2] + 0.5 * p[:, 1]).cpu().numpy()
            wps.append(wp)
            sps.append((sp.float() * 100.0).cpu().numpy())
    model.set_static_kv(None)
    return np.concatenate(wps), np.concatenate(sps)


def _measure_layer_cosines(model: ZeroberryASNet, samples: list[dict[str, Any]], device: str) -> dict[str, float]:
    """Measure cosine similarity & L2 drift between untouched board tokens at L6 and true L9 input (after L9 LN)."""
    cos_all = []
    max_drift_per_cand = []
    with torch.no_grad():
        for s in samples[:80]:
            b = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in s["batch"].items()}
            x, _, np_mask, _, _ = model.embed_tokens(
                board_tiles=b["board_tiles"], board_is_blank=b["board_is_blank"],
                cross_sets=b["cross_sets"], cross_scores=b["cross_scores"], anchors=b["anchors"],
                newly_placed=b["newly_placed"], leave_counts=b["leave_counts"],
                unseen_counts=b["unseen_counts"], pre_scalars=b["pre_scalars"],
                move_type=b["move_type"], move_score=b["move_score"],
                tiles_played=b["tiles_played"], is_bingo=b["is_bingo"],
            )
            for li in range(6):
                x = model.blocks[li](x)
            x6 = x.clone()
            for li in range(6, 9):
                x = model.blocks[li](x)
            x9 = x
            ln9 = model.blocks[9].ln1
            h6 = ln9(x6)[:, 1:226, :]
            h9 = ln9(x9)[:, 1:226, :]
            untouched = (np_mask == 0)  # [K, 225]
            c = torch.nn.functional.cosine_similarity(h6, h9, dim=-1)  # [K, 225]
            cos_all.append(c[untouched].cpu().numpy())
            # per-candidate min cosine (max drift) over untouched squares
            c_masked = torch.where(untouched, c, torch.ones_like(c))
            max_drift_per_cand.append((1.0 - c_masked.min(dim=-1).values).cpu().numpy())
    ca = np.concatenate(cos_all)
    md = np.concatenate(max_drift_per_cand)
    return {
        "mean_cos": round(float(ca.mean()), 6),
        "p01_cos": round(float(np.percentile(ca, 1)), 6),
        "min_cos": round(float(ca.min()), 6),
        "mean_max_drift": round(float(md.mean()), 6),
        "p99_max_drift": round(float(np.percentile(md, 99)), 6),
    }


def _bench_h100(model: ZeroberryASNet, sample_batch: dict[str, torch.Tensor], device: str) -> dict[str, Any]:
    """Benchmark H100 BF16 latency & peak VRAM across batch sizes for sparse_last vs streamed vs fused vs live_active."""
    results: dict[str, Any] = {}
    base_k = sample_batch["board_tiles"].shape[0]
    for B in (18, 64, 128, 256, 512, 768):
        rep = (B + base_k - 1) // base_k
        inp = {
            k: (v.repeat((rep,) + (1,) * (v.ndim - 1))[:B].to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in sample_batch.items()
        }
        row: dict[str, Any] = {}
        configs = [
            ("sparse_L9", None, "streamed", False),
            ("streamed_L6", 6, "streamed", False),
            ("fused_L6", 6, "fused", False),
            ("live_act_L6", 6, "live_active", False),
            ("streamed_L7", 7, "streamed", False),
            ("sparse_L9_comp", None, "streamed", True),
            ("streamed_L6_comp", 6, "streamed", True),
            ("fused_L6_comp", 6, "fused", True),
        ]
        for cname, cut, mode, do_comp in configs:
            model.set_static_kv(cut, mode=mode)
            fn = torch.compile(model) if do_comp else model
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                for _ in range(5):
                    fn(
                        board_tiles=inp["board_tiles"], board_is_blank=inp["board_is_blank"],
                        cross_sets=inp["cross_sets"], cross_scores=inp["cross_scores"], anchors=inp["anchors"],
                        newly_placed=inp["newly_placed"], leave_counts=inp["leave_counts"],
                        unseen_counts=inp["unseen_counts"], pre_scalars=inp["pre_scalars"],
                        move_type=inp["move_type"], move_score=inp["move_score"],
                        tiles_played=inp["tiles_played"], is_bingo=inp["is_bingo"],
                    )
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                iters = 30 if B <= 256 else 15
                for _ in range(iters):
                    fn(
                        board_tiles=inp["board_tiles"], board_is_blank=inp["board_is_blank"],
                        cross_sets=inp["cross_sets"], cross_scores=inp["cross_scores"], anchors=inp["anchors"],
                        newly_placed=inp["newly_placed"], leave_counts=inp["leave_counts"],
                        unseen_counts=inp["unseen_counts"], pre_scalars=inp["pre_scalars"],
                        move_type=inp["move_type"], move_score=inp["move_score"],
                        tiles_played=inp["tiles_played"], is_bingo=inp["is_bingo"],
                    )
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / iters
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            row[cname] = {"ms": round(ms, 3), "peak_mb": round(peak_mb, 1)}
            if do_comp:
                torch._dynamo.reset()
        model.set_static_kv(None)
        results[f"B={B}"] = row
    return results


def main() -> None:
    device = "cuda:0"
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(str(WDIR / "zeroberry-q-1.8m.pt"), device=device, use_bf16=True)
    print("Harvesting fresh disjoint VAL_SEED + 460000 turns (32 games)...", flush=True)
    samples = _harvest_batches(ctx, q_pol, n_pairs=32, seed_offset=460000)
    total_cands = sum(s["K"] for s in samples)
    bags = np.concatenate([np.full(s["K"], s["bag"], dtype=np.int32) for s in samples])
    mtypes = np.concatenate([s["batch"]["move_type"].numpy() for s in samples])
    print(f"Harvested {len(samples)} turns, {total_cands} candidates (bag<=7: {(bags<=7).sum()}, bag 8..14: {((bags>=8)&(bags<=14)).sum()}, bag>=15: {(bags>=15).sum()})", flush=True)

    models = {
        "as_a": _load_as_model(WDIR / "zeroberry-as-7.2m-a.pt", device),
        "as_b": _load_as_model(WDIR / "zeroberry-as-7.2m-b.pt", device),
        "as_c": _load_as_model(WDIR / "zeroberry-as-7.2m-c.pt", device),
    }

    report: dict[str, Any] = {
        "n_turns": len(samples),
        "n_cands": total_cands,
        "parity_fp32": {},
        "cosines_l6_l9": {},
        "knee_curve_bf16": {},
        "outlier_autopsy": {},
    }

    # 1. Exact FP32 parity check on first 20 turns
    sub20 = samples[:20]
    for mn, m in models.items():
        wp_d, sp_d = _eval_samples(m, sub20, device, torch.float32, sparse_last_block=False)
        wp_s, sp_s = _eval_samples(m, sub20, device, torch.float32, sparse_last_block=True)
        wp_l9s, _ = _eval_samples(m, sub20, device, torch.float32, static_kv_cutoff=9, static_kv_mode="streamed")
        wp_l9f, _ = _eval_samples(m, sub20, device, torch.float32, static_kv_cutoff=9, static_kv_mode="fused")
        wp_l6s, _ = _eval_samples(m, sub20, device, torch.float32, static_kv_cutoff=6, static_kv_mode="streamed")
        wp_l6f, _ = _eval_samples(m, sub20, device, torch.float32, static_kv_cutoff=6, static_kv_mode="fused")
        report["parity_fp32"][mn] = {
            "dense_vs_sparse_max_pp": float(np.max(np.abs(wp_d - wp_s)) * 100.0),
            "sparse_vs_L9stream_max_pp": float(np.max(np.abs(wp_s - wp_l9s)) * 100.0),
            "sparse_vs_L9fused_max_pp": float(np.max(np.abs(wp_s - wp_l9f)) * 100.0),
            "L6stream_vs_L6fused_max_pp": float(np.max(np.abs(wp_l6s - wp_l6f)) * 100.0),
        }
        report["cosines_l6_l9"][mn] = _measure_layer_cosines(m, samples, device)
    print("FP32 Parity:", json.dumps(report["parity_fp32"], indent=2), flush=True)
    print("L6->L9 Cosines:", json.dumps(report["cosines_l6_l9"], indent=2), flush=True)

    # 2. Full L=4..9 knee curve + 4-hypothesis outlier autopsy across all harvested candidates
    ref_bf16: dict[str, np.ndarray] = {}
    ref_fp32: dict[str, np.ndarray] = {}
    for mn, m in models.items():
        ref_bf16[mn], _ = _eval_samples(m, samples, device, torch.bfloat16, sparse_last_block=True)
        ref_fp32[mn], _ = _eval_samples(m, samples, device, torch.float32, sparse_last_block=True)
        curve: dict[str, Any] = {}
        for L in (4, 5, 6, 7, 8, 9):
            wp_l, _ = _eval_samples(m, samples, device, torch.bfloat16, static_kv_cutoff=L, static_kv_mode="streamed")
            err = np.abs(wp_l - ref_bf16[mn]) * 100.0
            curve[f"L={L}"] = {
                "rmse_pp": round(float(np.sqrt(np.mean(err**2))), 4),
                "p99_pp": round(float(np.percentile(err, 99)), 4),
                "max_pp": round(float(err.max()), 4),
                "mid_rmse_pp": round(float(np.sqrt(np.mean(err[bags >= 15]**2))), 4),
                "mid_max_pp": round(float(err[bags >= 15].max()), 4),
                "le7_rmse_pp": round(float(np.sqrt(np.mean(err[bags <= 7]**2))), 4),
                "le7_max_pp": round(float(err[bags <= 7].max()), 4),
            }
        # Also evaluate L=6 FP32, L=6 fused BF16, and L=6 live_active BF16!
        wp_l6_fp32, _ = _eval_samples(m, samples, device, torch.float32, static_kv_cutoff=6, static_kv_mode="streamed")
        wp_l6_fused, _ = _eval_samples(m, samples, device, torch.bfloat16, static_kv_cutoff=6, static_kv_mode="fused")
        wp_l6_live, _ = _eval_samples(m, samples, device, torch.bfloat16, static_kv_cutoff=6, static_kv_mode="live_active")
        wp_l6_str, _ = _eval_samples(m, samples, device, torch.bfloat16, static_kv_cutoff=6, static_kv_mode="streamed")

        e_str = np.abs(wp_l6_str - ref_bf16[mn]) * 100.0
        e_fp32 = np.abs(wp_l6_fp32 - ref_fp32[mn]) * 100.0
        e_fused = np.abs(wp_l6_fused - ref_bf16[mn]) * 100.0
        e_live = np.abs(wp_l6_live - ref_bf16[mn]) * 100.0
        top50 = np.argsort(-e_str)[:50]

        report["knee_curve_bf16"][mn] = curve
        report["outlier_autopsy"][mn] = {
            "L6_stream_bf16": {"rmse_pp": round(float(np.sqrt(np.mean(e_str**2))), 4), "max_pp": round(float(e_str.max()), 4), "top50_mean_pp": round(float(e_str[top50].mean()), 4)},
            "L6_stream_fp32": {"rmse_pp": round(float(np.sqrt(np.mean(e_fp32**2))), 4), "max_pp": round(float(e_fp32.max()), 4), "top50_mean_pp": round(float(e_fp32[top50].mean()), 4)},
            "L6_fused_bf16": {"rmse_pp": round(float(np.sqrt(np.mean(e_fused**2))), 4), "max_pp": round(float(e_fused.max()), 4), "top50_mean_pp": round(float(e_fused[top50].mean()), 4)},
            "L6_live_active_bf16": {"rmse_pp": round(float(np.sqrt(np.mean(e_live**2))), 4), "max_pp": round(float(e_live.max()), 4), "top50_mean_pp": round(float(e_live[top50].mean()), 4)},
            "by_move_type_rmse_pp": {
                "place": round(float(np.sqrt(np.mean(e_str[mtypes == 0]**2))), 4) if np.any(mtypes == 0) else 0.0,
                "exch": round(float(np.sqrt(np.mean(e_str[mtypes == 1]**2))), 4) if np.any(mtypes == 1) else 0.0,
                "pass": round(float(np.sqrt(np.mean(e_str[mtypes == 2]**2))), 4) if np.any(mtypes == 2) else 0.0,
            },
            "top50_bag_counts": {
                "bag_le7": int((bags[top50] <= 7).sum()),
                "bag_8_14": int(((bags[top50] >= 8) & (bags[top50] <= 14)).sum()),
                "bag_15_28": int(((bags[top50] >= 15) & (bags[top50] <= 28)).sum()),
                "bag_29_plus": int((bags[top50] >= 29).sum()),
            },
            "top50_mtype_counts": {
                "place": int((mtypes[top50] == 0).sum()),
                "exch": int((mtypes[top50] == 1).sum()),
                "pass": int((mtypes[top50] == 2).sum()),
            },
        }
        print(f"\n--- {mn} Knee Curve (BF16) ---", flush=True)
        for lk, lv in curve.items():
            print(f"  {lk}: all={lv['rmse_pp']:.4f}pp (p99={lv['p99_pp']:.3f}, max={lv['max_pp']:.2f}) | mid>=15={lv['mid_rmse_pp']:.4f}pp (max={lv['mid_max_pp']:.2f}) | bag<=7={lv['le7_rmse_pp']:.4f}pp (max={lv['le7_max_pp']:.2f})", flush=True)
        print(f"  Autopsy: {json.dumps(report['outlier_autopsy'][mn])}", flush=True)

    # 3. H100 BF16 benchmark on as_a
    print("\nRunning H100 BF16 microbenchmark (B=18..768, eager & compiled)...", flush=True)
    report["h100_bench"] = _bench_h100(models["as_a"], samples[5]["batch"], device)
    for bk, bv in report["h100_bench"].items():
        sp_e = bv["sparse_L9"]["ms"] / bv["streamed_L6"]["ms"]
        sp_ef = bv["sparse_L9"]["ms"] / bv["fused_L6"]["ms"]
        sp_c = bv["sparse_L9_comp"]["ms"] / bv["streamed_L6_comp"]["ms"]
        sp_cf = bv["sparse_L9_comp"]["ms"] / bv["fused_L6_comp"]["ms"]
        print(
            f"  {bk:5s} | eager: L9={bv['sparse_L9']['ms']:6.3f}ms ({bv['sparse_L9']['peak_mb']:5.0f}M) -> strL6={bv['streamed_L6']['ms']:6.3f}ms ({sp_e:.2f}x, {bv['streamed_L6']['peak_mb']:5.0f}M) | fusL6={bv['fused_L6']['ms']:6.3f}ms ({sp_ef:.2f}x, {bv['fused_L6']['peak_mb']:5.0f}M) "
            f"|| comp: L9={bv['sparse_L9_comp']['ms']:6.3f}ms -> strL6={bv['streamed_L6_comp']['ms']:6.3f}ms ({sp_c:.2f}x) | fusL6={bv['fused_L6_comp']['ms']:6.3f}ms ({sp_cf:.2f}x)",
            flush=True,
        )

    out_p = ROOT / "runs/r26-static-kv-and-belief/track_a_gate0_autopsy.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
