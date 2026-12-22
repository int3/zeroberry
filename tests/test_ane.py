"""Unit tests for Apple Neural Engine (CoreML FP16) hybrid runners (`zeroberry/models/ane.py`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from zeroberry.env import GameContext, VecGameEnv, default_data_dir
from zeroberry.models.afterstate import AfterStateRerankerPolicy, AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.ane import _ANEAfterStateCore, _ANEQTrunkCore, is_ane_available
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, encode_bonus_types


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and is_ane_available()),
    reason="Requires macOS Apple Silicon MPS + built libcoreml_ane.dylib",
)
def test_ane_hybrid_parity_and_opt_out(monkeypatch, tmp_path):
    pytest.importorskip("coremltools")
    monkeypatch.setenv("ZEROBERRY_COREML_CACHE", str(tmp_path / "coreml_cache"))

    use_wmp = (default_data_dir() / "lexica" / "NWL23.wmp").is_file()
    with GameContext(use_wmp=use_wmp) as ctx, VecGameEnv(ctx, batch_size=32, num_threads=2) as vec:
        torch.manual_seed(42)
        bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        q_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1)
        as_cfg = AfterstateModelConfig(d_model=32, n_heads=2, n_layers=1)

        q_net_cpu = ZeroBerryQNet(q_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
        q_net_hyb = ZeroBerryQNet(q_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
        q_net_hyb.load_state_dict(q_net_cpu.state_dict())

        as_net_cpu = ZeroBerryASNet(as_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
        as_net_hyb = ZeroBerryASNet(as_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
        as_net_hyb.load_state_dict(as_net_cpu.state_dict())

        q_cpu = NeuralQPolicy(q_net_cpu, device="cpu", use_bf16=False, tie_tol=0.0)
        q_hyb = NeuralQPolicy(q_net_hyb, device="mps", use_bf16=False, amp_dtype=torch.float16, tie_tol=0.0)
        assert q_hyb._ane_runner is not None and q_hyb._ane_runner.ready

        as_cpu = AfterStateRerankerPolicy(ctx, q_cpu, as_net_cpu, top_k=4, num_threads=2, device="cpu", use_bf16=False, tie_tol=0.0)
        as_hyb = AfterStateRerankerPolicy(ctx, q_hyb, as_net_hyb, top_k=4, num_threads=2, device="mps", use_bf16=False, amp_dtype=torch.float16, tie_tol=0.0)
        assert as_hyb._has_ane

        try:
            seeds = np.arange(100_100, 100_132, dtype=np.uint64)
            vec.reset_paired(seeds, np.zeros(32, dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            live = np.ones(32, dtype=bool)

            live_envs = np.arange(32, dtype=np.int32)
            with torch.inference_mode():
                # 1. Exact FP32 algebraic equivalence of ANE Conv1x1/split-head reformulation
                tok_q = q_net_cpu.embed_tokens(
                    board_tiles=torch.from_numpy(obs.board_tiles[:8].reshape(8, 225)),
                    board_is_blank=torch.from_numpy(obs.board_is_blank[:8].reshape(8, 225)),
                    cross_sets=torch.from_numpy(obs.cross_sets[:8].astype(np.int32).reshape(8, 225, 2)),
                    cross_scores=torch.from_numpy(obs.cross_scores[:8].reshape(8, 225, 2)),
                    anchors=torch.from_numpy(obs.anchors[:8].reshape(8, 225, 2)),
                    my_rack=torch.from_numpy(obs.my_rack[:8]),
                    unseen_counts=torch.from_numpy(obs.unseen_counts[:8]),
                    scalars=torch.from_numpy(obs.scalars[:8, :6]),
                )
                ref_cls, ref_sq, ref_tile, _, _ = q_net_cpu.encode_board_with_perim(
                    board_tiles=torch.from_numpy(obs.board_tiles[:8].reshape(8, 225)),
                    board_is_blank=torch.from_numpy(obs.board_is_blank[:8].reshape(8, 225)),
                    cross_sets=torch.from_numpy(obs.cross_sets[:8].astype(np.int32).reshape(8, 225, 2)),
                    cross_scores=torch.from_numpy(obs.cross_scores[:8].reshape(8, 225, 2)),
                    anchors=torch.from_numpy(obs.anchors[:8].reshape(8, 225, 2)),
                    my_rack=torch.from_numpy(obs.my_rack[:8]),
                    unseen_counts=torch.from_numpy(obs.unseen_counts[:8]),
                    scalars=torch.from_numpy(obs.scalars[:8, :6]),
                )
                ane_cls, ane_sq, ane_tile = _ANEQTrunkCore(q_net_cpu).eval()(tok_q.transpose(1, 2).unsqueeze(2))
                assert float(torch.max(torch.abs(ane_cls - ref_cls))) < 1e-5
                assert float(torch.max(torch.abs(ane_sq - ref_sq))) < 1e-5
                assert float(torch.max(torch.abs(ane_tile - ref_tile))) < 1e-5

                # 2. End-to-end CoreML FP16 Hybrid ANE+MPS parity vs CPU FP32
                _, wp_qc, sp_qc, _, _, _ = q_cpu._score_csr_tensors_with_probs(obs, csr, live_envs)
                _, wp_qh, sp_qh, _, _, _ = q_hyb._score_csr_tensors_with_probs(obs, csr, live_envs)
            wp_qh_np = wp_qh.cpu().numpy()
            sp_qh_np = sp_qh.cpu().numpy()
            assert np.all(np.isfinite(wp_qh_np))
            assert float(np.max(np.abs(wp_qh_np - wp_qc.cpu().numpy()))) < 5e-3
            assert float(np.max(np.abs(sp_qh_np - sp_qc.cpu().numpy()))) < 1.5

            # 32 envs x top_k=2 -> 64 after-states (exercises both ANE and MPS slices)
            acts = np.zeros(32, dtype=np.int32)
            _, wdl_ac, sp_ac = as_cpu.score_selected_moves(obs, csr, live, acts, fast_single=True)
            _, wdl_ah, sp_ah = as_hyb.score_selected_moves(obs, csr, live, acts, fast_single=True)
            wp_ac = wdl_ac[:, 2] + 0.5 * wdl_ac[:, 1]
            wp_ah = wdl_ah[:, 2] + 0.5 * wdl_ah[:, 1]
            assert np.all(np.isfinite(wp_ah))
            assert float(np.max(np.abs(wp_ah - wp_ac))) < 5e-3
            assert float(np.max(np.abs(sp_ah - sp_ac))) < 2.5
            # Exact FP32 algebraic equivalence of _ANEAfterStateCore
            with torch.inference_mode():
                tok_a = torch.randn(8, as_cfg.d_model, 1, 253)
                lw_a = torch.full((8, 27, 1), 1.0 / 27.0)
                nw_a = torch.full((8, 225, 1), 1.0 / 225.0)
                w_ane32, s_ane32 = _ANEAfterStateCore(as_net_cpu).eval()(tok_a, lw_a, nw_a)
                x_ref = tok_a.squeeze(2).transpose(1, 2)
                for blk in as_net_cpu.blocks:
                    x_ref = blk(x_ref)
                x_ref = as_net_cpu.trunk_ln(x_ref)
                c_o = x_ref[:, 0, :]
                lp = torch.bmm(lw_a.transpose(1, 2), x_ref[:, 226:253, :]).squeeze(1)
                npp = torch.bmm(nw_a.transpose(1, 2), x_ref[:, 1:226, :]).squeeze(1)
                h_r = torch.nn.functional.gelu(as_net_cpu.head_ln1(as_net_cpu.head_fc1(torch.cat([c_o, lp, npp], dim=-1))))
                h_r = torch.nn.functional.gelu(as_net_cpu.head_ln2(as_net_cpu.head_fc2(h_r)))
                assert float(torch.max(torch.abs(w_ane32 - as_net_cpu.wdl_head(h_r)))) < 1e-5
                assert float(torch.max(torch.abs(s_ane32 - as_net_cpu.spread_head(h_r).squeeze(-1)))) < 1e-5
            # Also exercise score_top_k with N=64 (>16) so hybrid ANE+MPS split runs on multi-cand batches
            _, _, wp_tk, sp_tk, nc_tk = as_hyb.score_top_k(obs, csr, live, top_k=2, fast_single=True)
            assert np.all(nc_tk == 2)
            assert np.all(np.isfinite(wp_tk))
            assert np.all(np.isfinite(sp_tk))

            # Verify use_ane=False wrapper sharing pre-cast as_model skips ANE handles & preserves FP32 heads
            as_shared = AfterStateRerankerPolicy(
                ctx, q_hyb, as_net_hyb, top_k=4, num_threads=2, device="mps",
                use_bf16=False, amp_dtype=torch.float16, tie_tol=0.0, use_ane=False,
            )
            try:
                assert not as_shared._has_ane
                assert as_shared._ane_runners == []
                assert as_net_hyb.cls_base.dtype == torch.float16
                assert as_net_hyb.wdl_head.weight.dtype == torch.float32
                assert as_net_hyb.spread_head.weight.dtype == torch.float32
            finally:
                as_shared.close()
            assert as_hyb._has_ane  # closing shared wrapper must not close parent's ANE runners
        finally:
            as_hyb.close()
            as_hyb.close()  # idempotent
            q_hyb.close()
            q_hyb.close()  # idempotent
            as_cpu.close()

        # Verify ZEROBERRY_NO_ANE=1 disables ANE cleanly
        monkeypatch.setenv("ZEROBERRY_NO_ANE", "1")
        assert not is_ane_available()
        q_net_noane = ZeroBerryQNet(q_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
        q_noane = NeuralQPolicy(q_net_noane, device="mps", use_bf16=False, amp_dtype=torch.float16, tie_tol=0.0)
        assert q_noane._ane_runner is None
        q_noane.close()
