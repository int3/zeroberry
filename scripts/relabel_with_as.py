#!/usr/bin/env python3
"""Relabel existing CRN multi-move shards with a trained ZeroBerry-AS teacher (strictly zero-prior).

Produces identical-schema `.npz` shards directly consumable by `scripts/train_distill.py` so a
fast single-pass `ZeroBerry-Q` student can distill noiseless post-move `ZeroBerry-AS` values
(optionally blended with the original CRN labels via `--crn-blend`).
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import numpy as np
import torch

from zeroberry.env import AfterstatePool, GameContext
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import encode_bonus_types, get_transpose_sq_perm


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Relabel CRN shards using ZeroBerry-AS teacher.")
    p.add_argument("--in-dir", required=True, help="Input CRN shard directory.")
    p.add_argument("--out-dir", required=True, help="Output relabeled shard directory.")
    p.add_argument("--as-checkpoint", required=True, help="Trained ZeroBerry-AS checkpoint.")
    p.add_argument("--as-extra-checkpoints", nargs="*", default=[], help="Optional extra ZeroBerry-AS checkpoints to ensemble.")
    p.add_argument("--worker", type=int, default=0, help="Shard stripe worker index.")
    p.add_argument("--num-workers", type=int, default=1, help="Total shard stripe workers.")
    p.add_argument("--crn-blend", type=float, default=0.30, help="Blend weight on original CRN targets (0.0=pure AS, 0.3=70% AS + 30% CRN).")
    p.add_argument("--batch-size", type=int, default=512, help="Parent states per batch (xK afterstates).")
    p.add_argument("--num-threads", type=int, default=24)
    p.add_argument("--tta-transpose", action="store_true", help="Average original + main-diagonal transposed AS predictions.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    in_files = sorted(glob.glob(str(Path(args.in_dir) / "*.npz")))
    if not in_files:
        raise SystemExit(f"No .npz shards found in {args.in_dir}")
    my_files = [f for i, f in enumerate(in_files) if i % args.num_workers == args.worker]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    use_bf16 = bool((not args.no_bf16) and device.type == "cuda")

    all_ckpts = [args.as_checkpoint, *(args.as_extra_checkpoints or [])]
    payloads = [torch.load(p, map_location="cpu", weights_only=False) for p in all_ckpts]
    sq_perm = get_transpose_sq_perm(device)

    t0 = time.perf_counter()
    total_states = 0
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        fwds = []
        for pl in payloads:
            mcfg = AfterstateModelConfig.from_dict(pl["model_config"])
            m = ZeroBerryASNet(
                config=mcfg,
                bonus_types=bonus_types,
                tile_counts=ctx.tile_counts,
                tile_scores=ctx.tile_scores,
            ).to(device).eval()
            m.load_state_dict(pl["model_state_dict"], strict=True)
            fwds.append(torch.compile(m, dynamic=True) if (args.compile and device.type == "cuda") else m)

        with AfterstatePool(ctx, num_threads=args.num_threads, initial_capacity=args.batch_size * 16) as pool:
            for shard_path in my_files:
                data = {k: v for k, v in np.load(shard_path).items()}
                n = int(data["board_tiles"].shape[0])
                k = int(data["move_type"].shape[1])

                new_sp = np.zeros((n, k), dtype=np.float32)
                new_wdl = np.zeros((n, k, 3), dtype=np.float32)
                new_opp = np.zeros((n, k), dtype=np.float32)

                bs = int(args.batch_size)
                for s in range(0, n, bs):
                    e = min(s + bs, n)
                    b = e - s
                    p_idx = np.repeat(np.arange(b, dtype=np.int32), k)
                    pre_bt = data["board_tiles"][s:e]
                    pre_bb = data["board_is_blank"][s:e]
                    pre_rack = data["my_rack"][s:e]
                    pre_unseen = data["unseen_counts"][s:e]
                    pre_sc = data["scalars"][s:e]
                    nc = data["num_cands"][s:e]

                    mt = data["move_type"][s:e].copy()
                    pad_m = np.arange(k, dtype=np.int32)[None, :] >= nc[:, None]
                    mt[pad_m] = 2

                    as_v = pool.compute(
                        pre_board_tiles=pre_bt,
                        pre_board_is_blank=pre_bb,
                        parent_idx=p_idx,
                        move_type=mt.reshape(-1),
                        row=data["row"][s:e].reshape(-1),
                        col=data["col"][s:e].reshape(-1),
                        direction=data["dir"][s:e].reshape(-1),
                        tiles_length=data["tiles_length"][s:e].reshape(-1),
                        tiles=data["tiles"][s:e].reshape(-1, 15),
                        tile_is_blank=data["tile_is_blank"][s:e].reshape(-1, 15),
                        copy_output=False,
                    )

                    lv_flat = data["leave_counts"][s:e].reshape(-1, 27)
                    mt_flat = mt.reshape(-1)
                    un_flat = np.repeat(pre_unseen, k, axis=0)
                    exch_m = mt_flat == 1
                    if np.any(exch_m):
                        rack_rep = np.repeat(pre_rack, k, axis=0)
                        returned = rack_rep[exch_m].astype(np.int16) - lv_flat[exch_m].astype(np.int16)
                        un_flat[exch_m] = np.clip(
                            un_flat[exch_m].astype(np.int16) + returned, 0, 255
                        ).astype(np.uint8)

                    def _t(a: np.ndarray) -> torch.Tensor:
                        if not a.flags["C_CONTIGUOUS"]:
                            a = np.ascontiguousarray(a)
                        return torch.from_numpy(a).to(device, non_blocking=True)

                    bt_t = _t(as_v.board_tiles)
                    bb_t = _t(as_v.board_is_blank)
                    cs_t = _t(as_v.cross_sets.astype(np.int32, copy=False))
                    csc_t = _t(as_v.cross_scores)
                    anc_t = _t(as_v.anchors)
                    np_t = _t(as_v.newly_placed)
                    lv_t = _t(lv_flat)
                    un_t = _t(un_flat)
                    sc_t = _t(np.repeat(pre_sc, k, axis=0))
                    mt_t = _t(mt_flat)
                    ms_t = _t(data["score"][s:e].reshape(-1))
                    tp_t = _t(data["tiles_played"][s:e].reshape(-1))
                    bg_t = _t(data["is_bingo"][s:e].reshape(-1))

                    with torch.inference_mode(), torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        probs_acc = None
                        sp_acc = None
                        opp_acc = None
                        n_views = 0
                        for fwd in fwds:
                            w_log, sp_norm, opp_norm = fwd(
                                bt_t, bb_t, cs_t, csc_t, anc_t, np_t, lv_t, un_t, sc_t, mt_t, ms_t, tp_t, bg_t
                            )
                            p1 = torch.softmax(w_log.float(), dim=-1)
                            s1 = sp_norm.float()
                            o1 = opp_norm.float() if opp_norm is not None else None
                            probs_acc = p1 if probs_acc is None else (probs_acc + p1)
                            sp_acc = s1 if sp_acc is None else (sp_acc + s1)
                            if o1 is not None:
                                opp_acc = o1 if opp_acc is None else (opp_acc + o1)
                            n_views += 1

                            if args.tta_transpose:
                                w_log2, sp_norm2, opp_norm2 = fwd(
                                    bt_t[:, sq_perm],
                                    bb_t[:, sq_perm],
                                    cs_t[:, sq_perm].flip(-1),
                                    csc_t[:, sq_perm].flip(-1),
                                    anc_t[:, sq_perm].flip(-1),
                                    np_t[:, sq_perm],
                                    lv_t, un_t, sc_t, mt_t, ms_t, tp_t, bg_t,
                                )
                                probs_acc = probs_acc + torch.softmax(w_log2.float(), dim=-1)
                                sp_acc = sp_acc + sp_norm2.float()
                                if opp_acc is not None and opp_norm2 is not None:
                                    opp_acc = opp_acc + opp_norm2.float()
                                n_views += 1

                        inv_v = 1.0 / float(n_views)
                        probs = probs_acc * inv_v
                        sp_f = sp_acc * inv_v
                        opp_f = (opp_acc * inv_v) if opp_acc is not None else None

                    new_sp[s:e] = (sp_f * 100.0).view(b, k).cpu().numpy()
                    new_wdl[s:e] = probs.view(b, k, 3).cpu().numpy()
                    if opp_f is not None:
                        new_opp[s:e] = (opp_f * 50.0).view(b, k).cpu().numpy()

                alpha = float(args.crn_blend)
                if alpha > 0.0:
                    data["sim_spread"] = (alpha * data["sim_spread"] + (1.0 - alpha) * new_sp).astype(np.float32)
                    data["sim_wdl"] = (alpha * data["sim_wdl"] + (1.0 - alpha) * new_wdl).astype(np.float32)
                    if "sim_opp_reply_score" in data:
                        data["sim_opp_reply_score"] = (
                            alpha * data["sim_opp_reply_score"] + (1.0 - alpha) * new_opp
                        ).astype(np.float32)
                else:
                    data["sim_spread"] = new_sp
                    data["sim_wdl"] = new_wdl
                    if "sim_opp_reply_score" in data:
                        data["sim_opp_reply_score"] = new_opp

                out_path = out_dir / Path(shard_path).name
                np.savez(out_path, **data)
                total_states += n

    dt = time.perf_counter() - t0
    print(
        f"[relabel_as w={args.worker}] Relabeled {len(my_files)} shards ({total_states:,} states) "
        f"in {dt:.1f}s ({total_states / max(dt, 1e-6):,.0f} states/s) -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
