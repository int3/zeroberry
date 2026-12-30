"""Unit tests for Apple Neural Engine (CoreML FP16) hybrid runners (`zeroberry/models/ane.py`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from zeroberry.env import GameContext, VecGameEnv, default_data_dir
from zeroberry.models.afterstate import AfterStateRerankerPolicy, AfterstateModelConfig, ZeroberryASNet
from zeroberry.models.ane import _ANEAfterStateCore, _ANEAfterStateCoreSparse, _ANEQTrunkCore, is_ane_available
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroberryQNet, encode_bonus_types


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

        q_net_cpu = ZeroberryQNet(q_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
        q_net_hyb = ZeroberryQNet(q_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
        q_net_hyb.load_state_dict(q_net_cpu.state_dict())

        as_net_cpu = ZeroberryASNet(as_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
        as_net_hyb = ZeroberryASNet(as_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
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
                # Exact FP32 algebraic equivalence of _ANEAfterStateCoreSparse (Q=35)
                np_sel_a = torch.zeros(8, 225, 7)
                np_w7_a = torch.zeros(8, 7, 1)
                nw_sparse_a = torch.zeros(8, 225, 1)
                for bi in range(8):
                    k_p = (bi % 7) + 1
                    sqs_p = torch.arange(k_p) * 17
                    for j_p in range(k_p):
                        np_sel_a[bi, sqs_p[j_p], j_p] = 1.0
                        np_w7_a[bi, j_p, 0] = 1.0 / k_p
                        nw_sparse_a[bi, sqs_p[j_p], 0] = 1.0 / k_p
                w_sd, s_sd = _ANEAfterStateCore(as_net_cpu).eval()(tok_a, lw_a, nw_sparse_a)
                w_sp, s_sp = _ANEAfterStateCoreSparse(as_net_cpu).eval()(tok_a, lw_a, np_sel_a, np_w7_a)
                assert float(torch.max(torch.abs(w_sp - w_sd))) < 1e-5
                assert float(torch.max(torch.abs(s_sp - s_sd))) < 1e-5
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
        q_net_noane = ZeroberryQNet(q_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
        q_noane = NeuralQPolicy(q_net_noane, device="mps", use_bf16=False, amp_dtype=torch.float16, tie_tol=0.0)
        assert q_noane._ane_runner is None
        q_noane.close()


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Requires macOS Apple Silicon MPS",
)
def test_metal_kernels_parity_and_subset_slice():
    from zeroberry.models.metal_kernels import get_metal_kernels
    from zeroberry.models.qnet import CoarseQHead

    mlib = get_metal_kernels()
    assert mlib is not None, "Expected torch.mps.compile_shader Metal kernels on Apple Silicon MPS"

    torch.manual_seed(7)
    use_wmp = (default_data_dir() / "lexica" / "NWL23.wmp").is_file()
    with GameContext(use_wmp=use_wmp) as ctx, VecGameEnv(ctx, batch_size=24, num_threads=2) as vec:
        vec.reset_paired(np.arange(200_100, 200_124, dtype=np.uint64), np.zeros(24, dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)

        # 1. CoarseQHead Metal kernel vs CPU FP32 (exercises place, exchange, pass, blanks, win_len < 15 & == 15)
        ch_cpu = CoarseQHead(d_q_hidden=64, d_sq=32, d_tc=16, r_sq=8, n_lv=8, d_h=32).eval()
        ch_mps = CoarseQHead(d_q_hidden=64, d_sq=32, d_tc=16, r_sq=8, n_lv=8, d_h=32)
        ch_mps.load_state_dict(ch_cpu.state_dict())
        ch_mps = ch_mps.to("mps").half().eval()
        ch_mps.fc2.float()

        B = 24
        cls_h = torch.randn(B, 64)
        sq_q = torch.randn(B, 225, 32)
        tc = torch.randn(B, 27, 16)
        ei = torch.from_numpy(csr.move_env_idx)
        mt = torch.from_numpy(csr.move_type)
        rw = torch.from_numpy(csr.row)
        cl = torch.from_numpy(csr.col)
        dr = torch.from_numpy(csr.dir)
        tl = torch.from_numpy(csr.tiles_length)
        tp = torch.from_numpy(csr.tiles_played)
        ti = torch.from_numpy(csr.tiles)
        tb = torch.from_numpy(csr.tile_is_blank)
        sc = torch.from_numpy(csr.score)
        lv = torch.from_numpy(csr.leave_counts)
        bg = torch.from_numpy(csr.is_bingo)
        with torch.inference_mode():
            for max_ml in (None, int(csr.tiles_length.max())):
                ref = ch_cpu(cls_h, sq_q, tc, ei, mt, rw, cl, dr, tl, tp, ti, tb, sc, lv, bg, max_move_len=max_ml)
                got = ch_mps(
                    cls_h.to("mps", dtype=torch.float16),
                    sq_q.to("mps", dtype=torch.float16),
                    tc.to("mps", dtype=torch.float16),
                    ei.to("mps"), mt.to("mps"), rw.to("mps"), cl.to("mps"), dr.to("mps"),
                    tl.to("mps"), tp.to("mps"), ti.to("mps"), tb.to("mps"), sc.to("mps"),
                    lv.to("mps"), bg.to("mps"),
                    max_move_len=max_ml,
                ).cpu()
                assert float(torch.max(torch.abs(got - ref))) < 5e-2
                assert float(torch.mean(torch.abs(got - ref))) < 5e-3

        # 2. ZeroberryQNet.embed_tokens (q_sq_feats) & contiguous subset live_envs slice
        q_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1)
        q_cpu = ZeroberryQNet(q_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores).eval()
        q_mps = ZeroberryQNet(q_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
        q_mps.load_state_dict(q_cpu.state_dict())
        q_mps = q_mps.to("mps").half().eval()
        with torch.inference_mode():
            x_ref = q_cpu.embed_tokens(
                torch.from_numpy(obs.board_tiles.reshape(B, 225)),
                torch.from_numpy(obs.board_is_blank.reshape(B, 225)),
                torch.from_numpy(obs.cross_sets.astype(np.int32).reshape(B, 225, 2)),
                torch.from_numpy(obs.cross_scores.reshape(B, 225, 2)),
                torch.from_numpy(obs.anchors.reshape(B, 225, 2)),
                torch.from_numpy(obs.my_rack),
                torch.from_numpy(obs.unseen_counts),
                torch.from_numpy(obs.scalars[:, :6]),
            )
            x_got = q_mps.embed_tokens(
                torch.from_numpy(obs.board_tiles.reshape(B, 225)).to("mps"),
                torch.from_numpy(obs.board_is_blank.reshape(B, 225)).to("mps"),
                torch.from_numpy(obs.cross_sets.astype(np.int32).reshape(B, 225, 2)).to("mps"),
                torch.from_numpy(obs.cross_scores.reshape(B, 225, 2)).to("mps"),
                torch.from_numpy(obs.anchors.reshape(B, 225, 2)).to("mps"),
                torch.from_numpy(obs.my_rack).to("mps"),
                torch.from_numpy(obs.unseen_counts).to("mps"),
                torch.from_numpy(obs.scalars[:, :6]).to("mps"),
            ).float().cpu()
            assert float(torch.max(torch.abs(x_got - x_ref))) < 5e-3

        # 3. ZeroberryASNet.embed_tokens (as_sq_pcs_feats) with use_playable_cs=True and False
        for use_pcs in (False, True):
            as_cfg = AfterstateModelConfig(d_model=32, n_heads=2, n_layers=1, use_playable_cs=use_pcs)
            a_cpu = ZeroberryASNet(as_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores).eval()
            a_mps = ZeroberryASNet(as_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
            a_mps.load_state_dict(a_cpu.state_dict())
            a_mps = a_mps.to("mps").half().eval()
            np_m = torch.zeros((B, 225), dtype=torch.uint8)
            np_m[:, :3] = 1
            mt0 = torch.zeros((B,), dtype=torch.uint8)
            ms0 = torch.full((B,), 25, dtype=torch.int16)
            tp0 = torch.full((B,), 3, dtype=torch.uint8)
            bg0 = torch.zeros((B,), dtype=torch.uint8)
            with torch.inference_mode():
                xa_ref, *_ = a_cpu.embed_tokens(
                    torch.from_numpy(obs.board_tiles.reshape(B, 225)),
                    torch.from_numpy(obs.board_is_blank.reshape(B, 225)),
                    torch.from_numpy(obs.cross_sets.astype(np.int32).reshape(B, 225, 2)),
                    torch.from_numpy(obs.cross_scores.astype(np.int16).reshape(B, 225, 2)),
                    torch.from_numpy(obs.anchors.reshape(B, 225, 2)),
                    np_m,
                    torch.from_numpy(obs.my_rack),
                    torch.from_numpy(obs.unseen_counts),
                    torch.from_numpy(obs.scalars[:, :6]),
                    mt0, ms0, tp0, bg0,
                )
                xa_got, *_ = a_mps.embed_tokens(
                    torch.from_numpy(obs.board_tiles.reshape(B, 225)).to("mps"),
                    torch.from_numpy(obs.board_is_blank.reshape(B, 225)).to("mps"),
                    torch.from_numpy(obs.cross_sets.astype(np.int32).reshape(B, 225, 2)).to("mps"),
                    torch.from_numpy(obs.cross_scores.astype(np.int16).reshape(B, 225, 2)).to("mps"),
                    torch.from_numpy(obs.anchors.reshape(B, 225, 2)).to("mps"),
                    np_m.to("mps"),
                    torch.from_numpy(obs.my_rack).to("mps"),
                    torch.from_numpy(obs.unseen_counts).to("mps"),
                    torch.from_numpy(obs.scalars[:, :6]).to("mps"),
                    mt0.to("mps"), ms0.to("mps"), tp0.to("mps"), bg0.to("mps"),
                )
                assert float(torch.max(torch.abs(xa_got.float().cpu() - xa_ref))) < 5e-3

        # 4. Contiguous non-zero-start live_envs subset slice parity in NeuralQPolicy
        q_pol_cpu = NeuralQPolicy(q_cpu, device="cpu", use_bf16=False, tie_tol=0.0)
        q_pol_mps = NeuralQPolicy(q_mps, device="mps", use_bf16=False, amp_dtype=torch.float16, tie_tol=0.0)
        try:
            sub_envs = np.arange(4, 20, dtype=np.int32)
            with torch.inference_mode():
                _, wp_c, sp_c, _, ei_c, vm_c = q_pol_cpu._score_csr_tensors_with_probs(obs, csr, sub_envs)
                _, wp_m, sp_m, _, ei_m, vm_m = q_pol_mps._score_csr_tensors_with_probs(obs, csr, sub_envs)
            assert vm_c is not None and vm_m is not None
            assert np.array_equal(vm_c, vm_m)
            assert torch.equal(ei_c, ei_m.cpu())
            assert float(torch.max(torch.abs(wp_m.cpu() - wp_c))) < 5e-3
            assert float(torch.max(torch.abs(sp_m.cpu() - sp_c))) < 1.5
        finally:
            q_pol_mps.close()


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and is_ane_available()),
    reason="Requires macOS Apple Silicon MPS + built libcoreml_ane.dylib",
)
def test_ane_ensemble_pipeline_parity(monkeypatch, tmp_path):
    pytest.importorskip("coremltools")
    monkeypatch.setenv("ZEROBERRY_COREML_CACHE", str(tmp_path / "coreml_cache"))

    use_wmp = (default_data_dir() / "lexica" / "NWL23.wmp").is_file()
    with GameContext(use_wmp=use_wmp) as ctx, VecGameEnv(ctx, batch_size=24, num_threads=2) as vec:
        torch.manual_seed(11)
        bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        q_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1)
        as_cfg = AfterstateModelConfig(d_model=32, n_heads=2, n_layers=1, use_playable_cs=True)

        q_cpu = NeuralQPolicy(
            ZeroberryQNet(q_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores),
            device="cpu", use_bf16=False, tie_tol=0.0,
        )
        ms_cpu = [
            ZeroberryASNet(as_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
            for _ in range(3)
        ]
        ms_hyb = [
            ZeroberryASNet(as_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
            for _ in range(3)
        ]
        for mc, mh in zip(ms_cpu, ms_hyb):
            mh.load_state_dict(mc.state_dict())

        as_cpu = AfterStateRerankerPolicy(
            ctx, q_cpu, ms_cpu[0], extra_as_models=ms_cpu[1:],
            top_k=2, num_threads=2, device="cpu", use_bf16=False, tta_transpose=True, tie_tol=0.0,
        )
        as_hyb = AfterStateRerankerPolicy(
            ctx, q_cpu, ms_hyb[0], extra_as_models=ms_hyb[1:],
            top_k=2, num_threads=2, device="mps", use_bf16=False, amp_dtype=torch.float16, tta_transpose=True, tie_tol=0.0,
        )
        try:
            vec.reset_paired(np.arange(300_100, 300_124, dtype=np.uint64), np.zeros(24, dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            live = np.ones(24, dtype=bool)
            acts = np.zeros(24, dtype=np.int32)
            # Exercise 0-tile (PASS/EXCHANGE) + 1..6-tile moves through real ANE sparse runner (no FP16 LN NaN)
            acts_pass = np.array(
                [int(csr.move_offsets[i + 1] - csr.move_offsets[i]) - 1 for i in range(24)],
                dtype=np.int32,
            )
            for use_tta in (True, False):
                as_cpu.tta_transpose = use_tta
                as_hyb.tta_transpose = use_tta
                for act_arr in (acts, acts_pass):
                    _, wdl_c, sp_c = as_cpu.score_selected_moves(obs, csr, live, act_arr, fast_single=False)
                    _, wdl_h, sp_h = as_hyb.score_selected_moves(obs, csr, live, act_arr, fast_single=False)
                    assert np.all(np.isfinite(wdl_h)) and np.all(np.isfinite(sp_h))
                    wp_c = wdl_c[:, 2] + 0.5 * wdl_c[:, 1]
                    wp_h = wdl_h[:, 2] + 0.5 * wdl_h[:, 1]
                    assert float(np.max(np.abs(wp_h - wp_c))) < 5e-3
                    assert float(np.max(np.abs(sp_h - sp_c))) < 2.5
        finally:
            as_hyb.close()
            as_cpu.close()


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and is_ane_available()),
    reason="Requires macOS Apple Silicon MPS + built libcoreml_ane.dylib",
)
def test_eg0_ane_and_metal_parity(monkeypatch, tmp_path):
    pytest.importorskip("coremltools")
    from zeroberry.models.ane import ANEEG0Runner, _ANEEG0CoreSparse
    from zeroberry.models.eg0 import EG0ModelConfig, ZeroberryEG0Net, delta_logits_to_mover_wp

    monkeypatch.setenv("ZEROBERRY_COREML_CACHE", str(tmp_path / "coreml_eg0_cache"))
    torch.manual_seed(17)
    cfg = EG0ModelConfig(d_model=32, n_heads=2, n_layers=2, d_ff=64, d_head_hidden=32, mode="delta")
    m_cpu = ZeroberryEG0Net(cfg).eval()
    m_mps = ZeroberryEG0Net(cfg).to("mps").eval()
    m_mps.load_state_dict(m_cpu.state_dict(), strict=True)
    m_mps.half()
    assert m_mps.delta_head is not None
    m_mps.delta_head.float()

    rng = np.random.default_rng(19)
    N = 16
    bt = rng.integers(0, 27, size=(N, 225), dtype=np.uint8)
    bb = (rng.random((N, 225)) < 0.03).astype(np.uint8) * (bt > 0)
    cs = rng.integers(0, 1 << 27, size=(N, 225, 2), dtype=np.int32)
    csc = rng.integers(0, 35, size=(N, 225, 2), dtype=np.int16)
    anc = (rng.random((N, 225, 2)) < 0.15).astype(np.uint8)
    mr = rng.integers(0, 2, size=(N, 27), dtype=np.uint8)
    or_ = rng.integers(0, 2, size=(N, 27), dtype=np.uint8)
    consec = np.zeros((N,), dtype=np.int16)
    turn = np.full((N,), 22, dtype=np.int16)
    lead = rng.integers(-30, 30, size=(N,), dtype=np.int32)

    inp_cpu = dict(
        board_tiles=torch.from_numpy(bt), board_is_blank=torch.from_numpy(bb),
        cross_sets=torch.from_numpy(cs), cross_scores=torch.from_numpy(csc),
        anchors=torch.from_numpy(anc), mover_rack=torch.from_numpy(mr),
        opp_rack=torch.from_numpy(or_), consec=torch.from_numpy(consec),
        turn=torch.from_numpy(turn),
    )
    inp_mps = {k: v.to("mps") for k, v in inp_cpu.items()}

    with torch.inference_mode():
        lg_dense = m_cpu(**inp_cpu, sparse_last_block=False)
        lg_q28 = m_cpu(**inp_cpu, sparse_last_block=True)
        assert float(torch.max(torch.abs(lg_dense - lg_q28))) < 1e-5

        # Algebraic FP32 equivalence of _ANEEG0CoreSparse
        x_cpu, mv_c, op_c = m_cpu.embed_tokens(**inp_cpu)
        op_w_c = (op_c / op_c.sum(dim=-1, keepdim=True).clamp(min=1.0)).unsqueeze(-1)
        mv_w_c = (mv_c / mv_c.sum(dim=-1, keepdim=True).clamp(min=1.0)).unsqueeze(-1)
        lg_core = _ANEEG0CoreSparse(m_cpu).eval()(x_cpu.transpose(1, 2).unsqueeze(2), op_w_c, mv_w_c)
        assert float(torch.max(torch.abs(lg_dense - lg_core))) < 1e-5

        # MPS FP16 + fused Metal kernel parity
        lg_mps = m_mps(**inp_mps).float().cpu()
        wp_ref = delta_logits_to_mover_wp(lg_dense, torch.from_numpy(lead)).numpy()
        wp_mps = delta_logits_to_mover_wp(lg_mps, torch.from_numpy(lead)).numpy()
        assert float(np.max(np.abs(wp_ref - wp_mps))) < 5e-3

        # CoreML ANE FP16 parity
        runner = ANEEG0Runner(m_cpu)
        try:
            assert runner.ready
            x_m, mv_m, op_m = m_mps.embed_tokens(**inp_mps)
            op_w_m = (op_m / op_m.sum(dim=-1, keepdim=True).clamp(min=1.0)).unsqueeze(-1)
            mv_w_m = (mv_m / mv_m.sum(dim=-1, keepdim=True).clamp(min=1.0)).unsqueeze(-1)
            lg_ane = torch.from_numpy(
                runner.predict_batches(
                    x_m.transpose(1, 2).unsqueeze(2).contiguous().to(torch.float16).cpu().numpy(),
                    op_w_m.contiguous().to(torch.float16).cpu().numpy(),
                    mv_w_m.contiguous().to(torch.float16).cpu().numpy(),
                )
            )
            wp_ane = delta_logits_to_mover_wp(lg_ane, torch.from_numpy(lead)).numpy()
            assert float(np.max(np.abs(wp_ref - wp_ane))) < 5e-3
        finally:
            runner.close()
            runner.close()
