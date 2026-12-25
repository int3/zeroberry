#!/usr/bin/env python3
"""Persistent multi-GPU HTTP server for Macondo native `autoplay` (`CUSTOM_BOT`).

Accepts ONLY strictly redacted public JSON payloads from `zeroberry_custom_bot_client.py`,
dispatches each turn across a pool of persistent GPU workers holding compiled ZeroBerry
models (`Q`, `AS` ensemble, optional `V_leaf`, optional `Belief v2`), and returns the
chosen move in Macondo `CUSTOM_BOT` JSON format.
"""

from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any

import numpy as np

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.gcg_redactor import csr_move_to_custom_bot_json, reconstruct_public_state


def _gpu_worker(cfg: dict[str, Any], req_q: mp.Queue, resp_q: mp.Queue) -> None:
    import torch
    from zeroberry.models.afterstate import AfterStateRerankerPolicy
    from zeroberry.search import OnlineASSearchPolicy, SearchConfig

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    gpu_id = int(cfg["gpu_id"])
    explicit_device = cfg.get("device")
    if explicit_device:
        device = str(explicit_device)
    else:
        device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu"
    if device.startswith("cuda"):
        cuda_idx = int(device.split(":", 1)[1]) if ":" in device else max(0, gpu_id)
        torch.cuda.set_device(cuda_idx)

    amp_map = {
        "auto": None,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    amp_dtype = amp_map[str(cfg.get("amp_dtype", "auto"))]
    use_amp_flag = (amp_dtype != torch.float32) and (device.startswith("cuda") or device.startswith("mps"))
    pool_threads = max(2, int(cfg.get("search_threads", 2))) if device.startswith("mps") else 2

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=str(cfg["agent"]),
            as_ckpt=str(cfg["as_checkpoint"]),
            extra_as_ckpts=list(cfg.get("as_extra_checkpoints") or []) or None,
            top_k=int(cfg["as_top_k"]),
            device=device,
            use_bf16=use_amp_flag,
            amp_dtype=amp_dtype,
            rank_mode=str(cfg["rank_mode"]),
            hybrid_bag_threshold=int(cfg["hybrid_bag_threshold"]),
            tta_transpose=bool(cfg["tta_transpose"]),
            compile_models=bool(cfg["compile"]),
            num_threads=pool_threads,
            coarse_head_ckpt=cfg.get("coarse_q_checkpoint"),
            coarse_filter_k=int(cfg.get("coarse_q_k", 64)),
        )
        leaf_as_pol = None
        if cfg.get("leaf_as_checkpoint"):
            leaf_as_pol = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx,
                proposal_ckpt=str(cfg["agent"]),
                as_ckpt=str(cfg["leaf_as_checkpoint"]),
                extra_as_ckpts=list(cfg.get("leaf_as_extra_checkpoints") or []) or None,
                top_k=int(cfg["as_top_k"]),
                device=device,
                use_bf16=use_amp_flag,
                amp_dtype=amp_dtype,
                rank_mode=str(cfg["rank_mode"]),
                hybrid_bag_threshold=int(cfg["hybrid_bag_threshold"]),
                tta_transpose=bool(cfg["tta_transpose"]),
                compile_models=bool(cfg["compile"]),
                num_threads=pool_threads,
            )

        rollout_as_pol = None
        cached_vleaf = None
        search_pol = None
        belief_pol = None
        inferrer_pol = None
        prev_vec = None
        if bool(cfg.get("use_search", True)):
            if cfg.get("rollout_as_checkpoint"):
                rollout_as_pol = AfterStateRerankerPolicy.from_checkpoints(
                    ctx=ctx,
                    proposal_ckpt=str(cfg["agent"]),
                    proposal_policy=as_pol.proposal_policy,
                    as_ckpt=str(cfg["rollout_as_checkpoint"]),
                    extra_as_ckpts=list(cfg.get("rollout_as_extra_checkpoints") or []) or None,
                    top_k=int(cfg["as_top_k"]),
                    device=device,
                    use_bf16=use_amp_flag,
                    amp_dtype=amp_dtype,
                    rank_mode=str(cfg["rank_mode"]),
                    hybrid_bag_threshold=int(cfg["hybrid_bag_threshold"]),
                    tta_transpose=False,
                    compile_models=bool(cfg["compile"]),
                    num_threads=pool_threads,
                )
            if cfg.get("cached_vleaf_checkpoint"):
                from zeroberry.models.vleaf import CachedVLeafEvaluator

                cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
                    str(cfg["cached_vleaf_checkpoint"]),
                    ctx=ctx,
                    base_as_ckpt=cfg.get("cached_vleaf_base_as_checkpoint"),
                    device=device,
                    use_bf16=use_amp_flag,
                    amp_dtype=amp_dtype,
                    num_threads=pool_threads,
                )
            s_cfg = SearchConfig(
                prop_k=int(cfg["as_top_k"]),
                search_m=int(cfg["search_m"]),
                worlds_r1=int(cfg["search_r1"]),
                halve_m2=int(cfg["search_halve_m2"]),
                worlds_r2=int(cfg["search_r2"]),
                halve_m3=int(cfg["search_halve_m3"]),
                worlds_r3=int(cfg["search_r3"]),
                leaf_mode=str(cfg["search_leaf_mode"]),
                stage1_leaf_mode=str(cfg["search_stage1_leaf_mode"]),
                stage3_leaf_mode=str(cfg["search_stage3_leaf_mode"]),
                leaf_fast_single=bool(cfg.get("search_leaf_fast_single", False)),
                rollout_as_min_bag=int(cfg.get("search_rollout_as_min_bag", 0)),
                opp_as_k=int(cfg["search_opp_as_k"]),
                late_bag_thresh=int(cfg["search_late_bag"]),
                hybrid_bag_thresh=int(cfg.get("search_hybrid_bag", 0)),
                late_worlds_cap=int(cfg["search_late_worlds_cap"]),
                late_include_stick=bool(cfg["search_late_include_stick"]),
                late_peg_v2=bool(cfg["search_late_peg_v2"]),
                late_peg_all_legal=bool(cfg.get("search_late_peg_all_legal", False)),
                late_peg_prop_k=int(cfg["search_late_peg_prop_k"]),
                late_halve_m2=int(cfg["search_late_halve_m2"]),
                late_worlds_r2=int(cfg["search_late_worlds_r2"]),
                late_stage1_tau_wp=float(cfg["search_late_stage1_tau_wp"]),
                late_search_m=int(cfg["search_late_search_m"]),
                late_prior_tau_wp=float(cfg["search_late_tau_wp"]),
                late_rollout_as_k=int(cfg["search_late_rollout_as_k"]),
                prior_tau_wp=float(cfg["search_tau_wp"]),
                calibrated_tau=tuple(cfg["search_calibrated_tau"]) if cfg.get("search_calibrated_tau") else None,
                early_exit_wp_gap=float(cfg["search_early_gap"]),
                prune_wp_gap=float(cfg["search_prune_gap"]),
                adaptive_halve_z=float(cfg["search_adaptive_halve_z"]),
                eoc_stop_eps=float(cfg.get("search_eoc_stop_eps", 0.0)),
                eoc_chunk_worlds=int(cfg.get("search_eoc_chunk_worlds", 96)),
                eoc_prune_cands=bool(cfg.get("search_eoc_prune_cands", False)),
                late_eoc=bool(cfg.get("search_late_eoc", False)),
                late_eoc_chunk_worlds=int(cfg.get("search_late_eoc_chunk_worlds", 48)),
                late_s1_eoc=bool(cfg.get("search_late_s1_eoc", False)),
                late_s1_eoc_chunk_worlds=int(cfg.get("search_late_s1_eoc_chunk_worlds", 16)),
                use_endgame_solver=bool(cfg["endgame_solver"]),
                eg_plies=int(cfg["eg_plies"]),
                eg_soft_sec=float(cfg["eg_soft_ms"]) / 1000.0,
                eg_hard_sec=float(cfg["eg_hard_ms"]) / 1000.0,
                eg_movegen_budget=int(cfg.get("eg_movegen_budget", 256_000)),
                eg_close_fw_margin=int(cfg["eg_close_fw_margin"]),
                eg_close_fw_exact_only=bool(cfg.get("eg_close_fw_exact_only", False)),
                eg_margin=int(cfg["eg_margin"]),
                late_eg_solve=bool(cfg["search_late_eg_solve"]),
                late_eg_max_bag=int(cfg.get("search_late_eg_max_bag", 14)),
                late_eg_soft_sec=float(cfg["search_late_eg_soft_ms"]) / 1000.0,
                late_eg_hard_sec=float(cfg["search_late_eg_hard_ms"]) / 1000.0,
                late_eg_movegen_budget=int(cfg.get("search_late_eg_movegen_budget", 8_000)),
                late_s1_eg_movegen_budget=int(cfg.get("search_late_s1_eg_movegen_budget", 0)),
                late_eg_retry=bool(cfg.get("search_late_eg_retry", False)),
                late_s1_eg_retry=(
                    None if cfg.get("search_late_s1_eg_retry") is None else bool(cfg.get("search_late_s1_eg_retry"))
                ),
                bag12_eg_retry=(
                    None if cfg.get("search_bag12_eg_retry") is None else bool(cfg.get("search_bag12_eg_retry"))
                ),
                late_eg_no_trunc_fw=bool(cfg.get("search_late_eg_no_trunc_fw", False)),
                bag12_eg_no_trunc_fw=(
                    None
                    if cfg.get("search_bag12_eg_no_trunc_fw") is None
                    else bool(cfg.get("search_bag12_eg_no_trunc_fw"))
                ),
                late_eg_dual_fb=bool(cfg.get("search_late_eg_dual_fb", False)),
                use_exact_bag1=bool(cfg["search_exact_bag1"]),
                bag1_m=int(cfg["search_bag1_m"]),
                bag1_eg_soft_sec=float(cfg["search_bag1_eg_soft_ms"]) / 1000.0,
                bag1_eg_hard_sec=float(cfg["search_bag1_eg_hard_ms"]) / 1000.0,
                bag1_eg_movegen_budget=int(cfg.get("search_bag1_eg_movegen_budget", 32_000)),
                use_exact_bag2=bool(cfg["search_exact_bag2"]),
                bag2_m=int(cfg["search_bag2_m"]),
                bag2_eg_soft_sec=float(cfg["search_bag2_eg_soft_ms"]) / 1000.0,
                bag2_eg_hard_sec=float(cfg["search_bag2_eg_hard_ms"]) / 1000.0,
                bag2_eg_movegen_budget=int(cfg.get("search_bag2_eg_movegen_budget", 32_000)),
                bag12_branch_and_bound=bool(cfg.get("search_bag12_bnb", True)),
                bag12_interval_bnb=bool(cfg.get("search_bag12_interval_bnb", False)),
                bag12_minimax_select=bool(cfg.get("search_bag12_minimax_select", False)),
                bag12_escalate_budget=int(cfg.get("search_bag12_escalate_budget", 0)),
                bag12_cand0_first=bool(cfg.get("search_bag12_cand0_first", False)),
                infer_importance_weight=False,
                infer_max_bag=(
                    int(cfg["belief_bma_max_bag"] if cfg.get("belief_bma_max_bag") is not None else cfg["belief_max_bag"])
                    if str(cfg.get("belief_mode", "neural")).lower() == "logit_bma"
                    else int(cfg["belief_max_bag"])
                ),
                num_threads=int(cfg["search_threads"]),
                seed=20261216 + int(cfg["worker_id"]) * 997,
            )
            search_pol = OnlineASSearchPolicy(
                ctx=ctx,
                as_policy=as_pol,
                cfg=s_cfg,
                leaf_as_policy=leaf_as_pol,
                cached_vleaf=cached_vleaf,
                rollout_as_policy=rollout_as_pol,
            )
            b_mode = str(cfg.get("belief_mode", "neural")).lower()
            bma_max_bag_val = cfg.get("belief_bma_max_bag")
            if bma_max_bag_val is None:
                bma_max_bag_val = cfg["belief_max_bag"]
            inferrer_pol = None
            if b_mode == "lagged_bma" and not cfg.get("belief_checkpoint"):
                raise ValueError("belief_mode='lagged_bma' requires 'belief_checkpoint'")
            if b_mode == "logit_bma":
                from zeroberry.rack_infer import build_bma_inferrer_from_cfg

                inferrer_pol = build_bma_inferrer_from_cfg(
                    ctx,
                    as_pol.proposal_policy,
                    cfg,
                    default_particles=128,
                    num_threads=int(cfg["search_threads"]),
                )
                prev_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
            elif cfg.get("belief_checkpoint"):
                from zeroberry.models.belief import NeuralRackBeliefPolicy

                neural_b = NeuralRackBeliefPolicy.from_checkpoint(
                    str(cfg["belief_checkpoint"]),
                    ctx=ctx,
                    device=device,
                    rerank_ckpt=cfg.get("belief_rerank_checkpoint"),
                    observer_q_ckpt=cfg.get("belief_observer_q"),
                    compile_observer=bool(cfg["compile"]),
                    rerank_scale=float(cfg["belief_rerank_scale"]),
                    # Keep Belief v2/v5 in FP32 on MPS (faster & 1000x tighter than FP16).
                    use_bf16=device.startswith("cuda") if (amp_dtype is None or device.startswith("mps")) else use_amp_flag,
                    amp_dtype=None if device.startswith("mps") else amp_dtype,
                    num_samples=int(cfg["belief_samples"]),
                    defensive_eps=float(cfg["belief_eps"]),
                    logit_scale=float(cfg["belief_scale"]),
                    max_bag=int(cfg["belief_max_bag"]),
                    min_bag=int(cfg["belief_min_bag"]),
                    num_threads=int(cfg["search_threads"]),
                    q_policy=as_pol.proposal_policy,
                )
                if b_mode == "lagged_bma":
                    from zeroberry.rack_infer import ZeroPriorLaggedBMAPolicy, build_bma_inferrer_from_cfg

                    bma_inf = build_bma_inferrer_from_cfg(
                        ctx,
                        as_pol.proposal_policy,
                        cfg,
                        default_particles=128,
                        num_threads=int(cfg["search_threads"]),
                    )
                    belief_pol = ZeroPriorLaggedBMAPolicy(neural_b, bma_inf)
                else:
                    belief_pol = neural_b
                prev_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)

        live1 = np.array([True], dtype=np.bool_)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                # Warm up compiled models
                vec.reset_paired(np.array([100000], dtype=np.uint64), np.array([0], dtype=np.int32))
                w_obs, w_csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                if search_pol is not None:
                    _ = search_pol.choose_move(vec, w_obs, w_csr, det_seed=1)
                else:
                    _ = as_pol(w_obs, w_csr, live1)
                resp_q.put(("ready", int(cfg["worker_id"])))

                while True:
                    item = req_q.get()
                    if item is None:
                        break
                    req_id, payload = item
                    try:
                        hist_len = int(belief_pol.model.config.hist_len) if belief_pol is not None else 6
                        st = reconstruct_public_state(payload, hist_len=hist_len)
                        vec.load_cgp(st.current_cgp, slot=0, turn_number=st.turn_number)
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        h_bytes = hashlib.blake2b(
                            f"{st.current_cgp}:{st.turn_number}".encode(), digest_size=8
                        ).digest()
                        det_s = max(1, int.from_bytes(h_bytes[:4], "little") & 0x7FFFFFFF)
                        inf_s = max(1, int.from_bytes(h_bytes[4:], "little") & 0x7FFFFFFF)

                        if search_pol is not None:
                            opp_post = None
                            if (
                                belief_pol is not None
                                and prev_vec is not None
                                and st.has_prev_opp
                                and st.prev_opp_cgp is not None
                                and st.prev_opp_board_tiles is not None
                                and st.last_public_opp_move is not None
                                and int(belief_pol.min_bag) <= st.bag_size <= int(belief_pol.max_bag)
                            ):
                                # Stateless HTTP server: reset lagged state per request so games never cross-contaminate!
                                if hasattr(belief_pol, "reset"):
                                    belief_pol.reset()
                                prev_vec.load_cgp(
                                    st.prev_opp_cgp, slot=0, turn_number=st.prev_opp_turn_number
                                )
                                opp_post = belief_pol.infer(
                                    obs,
                                    prev_vec,
                                    st.prev_opp_board_tiles,
                                    st.last_public_opp_move,
                                    st.last_opp_score,
                                    st.opp_hist_array,
                                    np.random.default_rng(inf_s),
                                )
                            elif (
                                inferrer_pol is not None
                                and prev_vec is not None
                                and st.has_prev_opp
                                and st.prev_opp_cgp is not None
                                and st.last_public_opp_move is not None
                                and int(inferrer_pol.min_bag) <= st.bag_size <= int(inferrer_pol.max_bag)
                            ):
                                prev_vec.load_cgp(
                                    st.prev_opp_cgp, slot=0, turn_number=st.prev_opp_turn_number
                                )
                                opp_post = inferrer_pol.infer(
                                    prev_vec,
                                    st.last_public_opp_move,
                                    obs.unseen_counts[0],
                                    st.bag_size,
                                    np.random.default_rng(inf_s),
                                )
                            move_local = search_pol.choose_move(
                                vec, obs, csr, det_seed=det_s, opp_posterior=opp_post
                            )
                        else:
                            move_local = int(as_pol(obs, csr, live1)[0])

                        lo = int(csr.move_offsets[0])
                        mv_json = csr_move_to_custom_bot_json(
                            st.board_tiles, csr, lo + move_local, st.my_rack_counts
                        )
                        resp_q.put(("ok", req_id, mv_json))
                    except Exception as exc:
                        import traceback
                        resp_q.put(("err", req_id, f"{exc}\n{traceback.format_exc()}"))
        finally:
            for x in (inferrer_pol, belief_pol, prev_vec, search_pol, cached_vleaf, rollout_as_pol, leaf_as_pol, as_pol):
                if x is not None:
                    x.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Persistent multi-GPU HTTP server for Macondo CUSTOM_BOT.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--device", default=None, help="Explicit PyTorch device override (e.g. 'mps', 'cpu', 'cuda:0'). Overrides --gpus.")
    p.add_argument("--amp-dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto", help="Inference precision override (default: auto = bf16 on CUDA, fp16 on MPS, fp32 on CPU).")
    p.add_argument("--search-threads", type=int, default=None, help="Optional override for per-worker C search threads (e.g. 4 on Apple Silicon).")
    src_grp = p.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--weights-dir", default=None, help="Path to downloaded Zeroberry weights directory (or manifest.json).")
    src_grp.add_argument("--spec-json", default=None, help="Path to JSON config matching eval_search_h2h spec.")
    args = p.parse_args(argv)

    if args.weights_dir:
        from zeroberry.manifest import load_release_defaults

        try:
            spec = load_release_defaults(args.weights_dir, preset="search")
        except (FileNotFoundError, ValueError) as exc:
            p.error(str(exc))
    else:
        spec = json.loads(Path(args.spec_json).read_text())
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    # Fill standard defaults
    base_cfg = {
        "as_top_k": 24,
        "rank_mode": "wp",
        "hybrid_bag_threshold": 21,
        "tta_transpose": True,
        "compile": True,
        "use_search": True,
        "search_m": 18,
        "search_r1": 128,
        "search_halve_m2": 6,
        "search_r2": 256,
        "search_halve_m3": 3,
        "search_r3": 384,
        "search_leaf_mode": "as_ply2_k1",
        "search_stage1_leaf_mode": "as_ply2_k1",
        "search_stage3_leaf_mode": "as_sym_de_ply2",
        "search_leaf_fast_single": False,
        "search_rollout_as_min_bag": 0,
        "search_opp_as_k": 8,
        "search_tau_wp": 0.02,
        "search_late_bag": 14,
        "search_hybrid_bag": 0,
        "search_late_search_m": 18,
        "search_late_halve_m2": 6,
        "search_late_worlds_cap": 160,
        "search_late_worlds_r2": 160,
        "search_late_stage1_tau_wp": 0.015,
        "search_late_tau_wp": 0.02,
        "search_late_rollout_as_k": 8,
        "search_late_include_stick": True,
        "search_late_peg_v2": True,
        "search_late_peg_prop_k": 48,
        "search_late_eg_solve": True,
        "search_late_eg_max_bag": 14,
        "search_late_eg_soft_ms": 10,
        "search_late_eg_hard_ms": 30,
        "search_exact_bag1": True,
        "search_bag1_m": 48,
        "search_bag1_eg_soft_ms": 30,
        "search_bag1_eg_hard_ms": 100,
        "search_exact_bag2": True,
        "search_bag2_m": 28,
        "search_bag2_eg_soft_ms": 50,
        "search_bag2_eg_hard_ms": 150,
        "endgame_solver": True,
        "eg_plies": 15,
        "eg_soft_ms": 1000,
        "eg_hard_ms": 3000,
        "eg_close_fw_margin": 20,
        "eg_margin": 150,
        "search_early_gap": 0.12,
        "search_prune_gap": 0.10,
        "search_adaptive_halve_z": 2.5,
        "search_threads": 2,
        "belief_scale": 1.0,
        "belief_eps": 0.15,
        "belief_samples": 1024,
        "belief_min_bag": 1,
        "belief_max_bag": 86,
        "belief_rerank_scale": 1.0,
    }
    base_cfg.update(spec)
    base_cfg["device"] = args.device
    base_cfg["amp_dtype"] = args.amp_dtype
    if args.search_threads is not None:
        base_cfg["search_threads"] = int(args.search_threads)

    ctx_mp = mp.get_context("spawn")
    req_q: mp.Queue = ctx_mp.Queue()
    resp_q: mp.Queue = ctx_mp.Queue()
    procs = []
    for w in range(int(args.workers)):
        w_cfg = dict(base_cfg)
        w_cfg["worker_id"] = w
        w_cfg["gpu_id"] = -1 if args.device else gpu_ids[w % len(gpu_ids)]
        pr = ctx_mp.Process(target=_gpu_worker, args=(w_cfg, req_q, resp_q))
        pr.start()
        procs.append(pr)

    # Wait for all GPU workers to warm up (fail fast if any worker exits unexpectedly)
    ready_cnt = 0
    while ready_cnt < int(args.workers):
        try:
            msg = resp_q.get(timeout=1.0)
        except queue.Empty:
            dead = [i for i, pr in enumerate(procs) if not pr.is_alive()]
            if dead:
                for pr in procs:
                    if pr.is_alive():
                        pr.terminate()
                raise RuntimeError(f"Worker process(es) {dead} exited during startup before becoming ready")
            continue
        if msg[0] == "ready":
            ready_cnt += 1
    dev_desc = f"device={args.device}" if args.device else f"GPUs {gpu_ids}"
    print(f"[zb-server] {ready_cnt} workers ready on {dev_desc}; listening on http://{args.host}:{args.port}", flush=True)

    pending: dict[int, tuple[threading.Event, list]] = {}
    pending_lock = threading.Lock()
    req_counter = [0]

    def _dispatcher() -> None:
        while True:
            msg = resp_q.get()
            if msg is None:
                break
            kind, rid, val = msg[0], msg[1], msg[2]
            with pending_lock:
                slot = pending.pop(rid, None)
            if slot is not None:
                ev, box = slot
                box.append((kind, val))
                ev.set()

    disp_t = threading.Thread(target=_dispatcher, daemon=True)
    disp_t.start()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok\n")
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/choose_move":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            ev = threading.Event()
            box: list = []
            with pending_lock:
                req_counter[0] += 1
                rid = req_counter[0]
                pending[rid] = (ev, box)
            req_q.put((rid, payload))
            ev.wait()
            kind, val = box[0]
            if kind == "ok":
                out = (json.dumps(val) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
            else:
                out = str(val).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

    server = ThreadingHTTPServer((args.host, int(args.port)), _Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        for _ in procs:
            req_q.put(None)
        for pr in procs:
            pr.join(timeout=5.0)
            if pr.is_alive():
                pr.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
