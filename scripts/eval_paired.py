#!/usr/bin/env python3
"""Canonical paired-seed evaluator for zeroberry.

Supports:
  --screen   (VAL_SEED=100_000,  2,000 pairs =  4,000 games, ~±1.2% CI)
  --confirm  (VAL_SEED=100_000, 10,000 pairs = 20,000 games, ~±0.56% CI)
  --test     (TEST_SEED=42,     10,000 pairs = 20,000 games, HELD-OUT ONLY)

Outputs structured JSON compatible with `runs/<run_id>/eval.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from zeroberry import (
    Policy,
    GameContext,
    evaluate_builtin_paired,
    evaluate_python_policy_paired_csr,
    evaluate_python_vs_python_paired_csr,
    get_eval_split_config,
)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _make_greedy_csr_policy(seed: int = 0):
    rng = np.random.default_rng(seed)

    def _fn(obs, csr, live):
        b = len(live)
        actions = np.full((b,), -1, dtype=np.int32)
        offsets = csr.move_offsets
        scores = csr.score
        for env_i in np.flatnonzero(live):
            lo = int(offsets[env_i])
            hi = int(offsets[env_i + 1])
            sc = scores[lo:hi]
            max_sc = sc.max()
            best = np.flatnonzero(sc == max_sc)
            actions[env_i] = int(best[0] if best.size == 1 else rng.choice(best))
        return actions

    return _fn


def _load_checkpoint_policy(
    ckpt_path: str,
    ctx: GameContext,
    device: str,
    tie_seed: int,
    use_bf16: bool = True,
    rank_mode: str = "wp",
    hybrid_bag_threshold: int = 7,
    tta_transpose: bool = False,
    compile_model: bool = False,
    chunk_size: int | None = None,
):
    from zeroberry.models.policy import NeuralQPolicy

    return NeuralQPolicy.from_checkpoint(
        ckpt_path,
        ctx=ctx,
        device=device,
        seed=tie_seed,
        use_bf16=use_bf16,
        rank_mode=rank_mode,
        hybrid_bag_threshold=hybrid_bag_threshold,
        tta_transpose=tta_transpose,
        compile_model=compile_model,
        chunk_size=chunk_size,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_help = "-h" in raw_argv or "--help" in raw_argv
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--weights-dir", default=None)
    pre_args, _ = pre.parse_known_args(raw_argv)

    p = argparse.ArgumentParser(description="Canonical paired-seed evaluator for zeroberry.")
    p.add_argument(
        "--weights-dir",
        default=None,
        help="Path to downloaded Zeroberry weights directory (or manifest.json) to auto-load primary Q+AS+TTA config.",
    )
    split_grp = p.add_mutually_exclusive_group(required=True)
    split_grp.add_argument(
        "--screen", action="store_true", help="Validation screen (VAL_SEED=100_000, 2k pairs)"
    )
    split_grp.add_argument(
        "--confirm", action="store_true", help="Validation confirm (VAL_SEED=100_000, 10k pairs)"
    )
    split_grp.add_argument(
        "--test", action="store_true", help="Held-out test (TEST_SEED=42, 10k pairs)"
    )

    p.add_argument(
        "--agent",
        default="greedy",
        help="Agent to evaluate: 'greedy', 'hasty', or path to a .pt checkpoint.",
    )
    p.add_argument(
        "--opponents",
        nargs="+",
        default=["greedy", "hasty"],
        help="Built-in opponents ('greedy', 'hasty') or checkpoint paths.",
    )
    p.add_argument(
        "--prev",
        default=None,
        help="Optional previous-generation checkpoint path (always logged under 'vs_prev').",
    )
    p.add_argument("--pairs", type=int, default=None, help="Override pair count (e.g. smoke test).")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rank-mode", choices=["wp", "spread", "hybrid"], default="wp")
    p.add_argument("--hybrid-bag-threshold", type=int, default=7)
    p.add_argument("--tta-transpose", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--as-checkpoint", default=None, help="Optional ZeroBerry-AS checkpoint to rerank --agent's top-K moves.")
    p.add_argument("--as-top-k", type=int, default=8, help="Top-K candidates passed to ZeroBerry-AS when --as-checkpoint is set.")
    p.add_argument("--crn-top-k", type=int, default=0, help="If >0, wrap agent in 2-ply CRN sim.")
    p.add_argument("--crn-worlds", type=int, default=8, help="CRN worlds per candidate when --crn-top-k>0.")
    p.add_argument("--crn-sim-batch", type=int, default=1024)
    p.add_argument("--crn-candidate-mode", choices=["neural_topk", "neural_plus_explore", "legacy_reserved"], default="neural_topk", help="Root candidate mode when --crn-top-k>0 (default: neural_topk).")
    p.add_argument("--crn-endgame-4ply", type=int, default=-1, help="Enable 4-ply CRN for bag <= threshold when --crn-top-k>0.")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False, help="Enable torch.compile(dynamic=True) for faster GPU eval.")
    p.add_argument("--chunk-size", type=int, default=None, help="Q-head CSR chunk size (default: 16384 on MPS, 262144 on CUDA/CPU).")
    p.add_argument("--tie-seed", type=int, default=0)
    p.add_argument("--lexicon", default="NWL23")
    p.add_argument("--run-id", default=None)
    p.add_argument("--out", type=Path, default=None, help="Write JSON output to this path.")

    if pre_args.weights_dir and not wants_help:
        from zeroberry.manifest import load_release_defaults

        known_dests = {a.dest for a in p._actions}
        try:
            manifest_defaults = load_release_defaults(pre_args.weights_dir, for_paired_eval=True)
        except (FileNotFoundError, ValueError) as exc:
            p.error(str(exc))
        p.set_defaults(**{k: v for k, v in manifest_defaults.items() if k in known_dests})

    return p.parse_args(raw_argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    split = "screen" if args.screen else ("confirm" if args.confirm else "test")
    if split == "test":
        print("[HELD-OUT TEST SPLIT (TEST_SEED=42) — MILESTONES & FINAL TABLES ONLY]")
    master_seed, default_pairs = get_eval_split_config(split)
    num_pairs = int(args.pairs) if args.pairs is not None else default_pairs
    split_label = split if args.pairs is None else f"{split}_custom_{num_pairs}"

    ctx = GameContext(lexicon=args.lexicon, use_wmp=True, use_rit=False)
    try:
        agent_str = str(args.agent)
        agent_is_builtin = agent_str in ("greedy", "hasty")
        agent_policy_enum = (
            Policy.GREEDY if agent_str == "greedy" else (Policy.HASTY if agent_str == "hasty" else None)
        )
        as_pol_ctx = None
        if args.as_checkpoint is not None:
            if agent_is_builtin:
                raise ValueError("--as-checkpoint requires a ZeroBerry-Q checkpoint as --agent")
            if args.crn_top_k > 0:
                raise ValueError("--as-checkpoint cannot be combined with --crn-top-k > 0 yet")
            from zeroberry.models.afterstate import AfterStateRerankerPolicy

            as_pol_ctx = AfterStateRerankerPolicy.from_checkpoints(
                proposal_ckpt=agent_str,
                as_ckpt=args.as_checkpoint,
                ctx=ctx,
                top_k=args.as_top_k,
                num_threads=args.num_threads,
                device=args.device,
                use_bf16=not args.no_bf16,
                rank_mode=args.rank_mode,
                hybrid_bag_threshold=args.hybrid_bag_threshold,
                tta_transpose=args.tta_transpose,
                seed=args.tie_seed,
                compile_models=args.compile,
            )
            agent_fn = as_pol_ctx
        else:
            agent_fn = (
                None
                if agent_is_builtin
                else _load_checkpoint_policy(
                    agent_str,
                    ctx=ctx,
                    device=args.device,
                    tie_seed=args.tie_seed,
                    use_bf16=not args.no_bf16,
                    rank_mode=args.rank_mode,
                    hybrid_bag_threshold=args.hybrid_bag_threshold,
                    tta_transpose=args.tta_transpose,
                    compile_model=args.compile,
                    chunk_size=args.chunk_size,
                )
            )

        payload: dict = {
            "run_id": args.run_id or Path(agent_str).stem,
            "agent": agent_str,
            "as_checkpoint": args.as_checkpoint,
            "as_top_k": int(args.as_top_k) if args.as_checkpoint else 0,
            "git_sha": _git_sha(),
            "lexicon": args.lexicon,
            "hasty_config": "classic_klv2_no_pat_no_pegadjust",
            "rank_mode": args.rank_mode,
            "hybrid_bag_threshold": args.hybrid_bag_threshold,
            "tta_transpose": bool(args.tta_transpose),
            "crn_top_k": int(args.crn_top_k),
            "crn_worlds": int(args.crn_worlds) if args.crn_top_k > 0 else 0,
            "crn_candidate_mode": args.crn_candidate_mode if args.crn_top_k > 0 else None,
            "crn_endgame_4ply": int(args.crn_endgame_4ply) if args.crn_top_k > 0 else -1,
            "split": split_label,
            "seed": master_seed,
            "pairs": num_pairs,
        }

        opp_entries: list[tuple[str | None, str]] = [(None, o) for o in args.opponents]
        if args.prev is not None:
            opp_entries.append(("vs_prev", str(args.prev)))

        for opp_idx, (explicit_key, opp_str) in enumerate(opp_entries):
            if opp_str in ("greedy", "hasty"):
                key = explicit_key or f"vs_{opp_str}"
                opp_enum = Policy.GREEDY if opp_str == "greedy" else Policy.HASTY
                if agent_is_builtin:
                    assert agent_policy_enum is not None
                    res = evaluate_builtin_paired(
                        ctx,
                        agent_policy_enum,
                        opp_enum,
                        num_pairs=num_pairs,
                        master_seed=master_seed,
                        num_threads=args.num_threads,
                    )
                else:
                    assert agent_fn is not None
                    if args.crn_top_k > 0:
                        from zeroberry.crn_sim import CRN2PlyEvaluator, evaluate_crn_2ply_paired

                        with CRN2PlyEvaluator(
                            ctx=ctx,
                            policy=agent_fn,
                            top_k=args.crn_top_k,
                            num_worlds=args.crn_worlds,
                            sim_batch_size=args.crn_sim_batch,
                            num_threads=args.num_threads,
                            seed=args.tie_seed + 313,
                            candidate_mode=args.crn_candidate_mode,
                            endgame_4ply_bag_thresh=args.crn_endgame_4ply,
                        ) as crn_eval:
                            res = evaluate_crn_2ply_paired(
                                ctx,
                                crn_eval,
                                opponent_policy=opp_enum,
                                num_pairs=num_pairs,
                                master_seed=master_seed,
                                parent_batch_size=args.batch_size,
                                num_threads=args.num_threads,
                            )
                    else:
                        res = evaluate_python_policy_paired_csr(
                            ctx,
                            agent_fn,
                            opponent_policy=opp_enum,
                            num_pairs=num_pairs,
                            master_seed=master_seed,
                            batch_size=args.batch_size,
                            num_threads=args.num_threads,
                            include_diagnostics=False,
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                print(res.format_summary(f"{payload['run_id']} vs {opp_str}"))
                payload[key] = res.to_dict(split=split_label, seed=master_seed)
            else:
                if agent_is_builtin:
                    raise ValueError(
                        f"Cannot evaluate built-in --agent {agent_str!r} against checkpoint {opp_str!r}; "
                        "pass the checkpoint as --agent and the built-in policy in --opponents."
                    )
                key = explicit_key or f"vs_{Path(opp_str).stem}"
                if key in payload:
                    key = f"{key}_{opp_idx}"
                import torch as _torch

                _opp_meta = _torch.load(opp_str, map_location="cpu", weights_only=False)
                _opp_tc = _opp_meta.get("train_config", {}) if isinstance(_opp_meta, dict) else {}
                opp_fn = _load_checkpoint_policy(
                    opp_str,
                    ctx=ctx,
                    device=args.device,
                    tie_seed=args.tie_seed + 1000 + opp_idx,
                    use_bf16=not args.no_bf16,
                    rank_mode=_opp_tc.get("rank_mode", "wp"),
                    hybrid_bag_threshold=int(_opp_tc.get("hybrid_bag_threshold", 7)),
                )
                assert agent_fn is not None
                res = evaluate_python_vs_python_paired_csr(
                    ctx,
                    agent_fn,
                    opp_fn,
                    num_pairs=num_pairs,
                    master_seed=master_seed,
                    batch_size=args.batch_size,
                    num_threads=args.num_threads,
                    include_diagnostics=False,
                    sort_by_equity=False,
                    sort_moves=False,
                )
                print(res.format_summary(f"{payload['run_id']} vs {opp_str}"))
                entry = res.to_dict(split=split_label, seed=master_seed)
                entry["opponent_checkpoint"] = opp_str
                payload[key] = entry

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2) + "\n")
            print(f"Wrote {args.out}")
    finally:
        if "as_pol_ctx" in locals() and as_pol_ctx is not None:
            as_pol_ctx.close()
        ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
