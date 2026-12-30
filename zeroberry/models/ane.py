"""Apple Neural Engine (CoreML FP16) hybrid accelerator for Zeroberry on Apple Silicon.

Exports Zeroberry-AS and Zeroberry-Q Transformer trunks in Apple's ANE-optimal
`[B, C, 1, S]` 1x1 Conv2d + channels-first LayerNorm layout, compiles them once into
a disk-cached `.mlmodelc` bundle, and invokes them via `build/libcoreml_ane.dylib`
(`ctypes`, releasing the Python GIL) so M4 ANE and M4 GPU (PyTorch MPS) execute
concurrently on split batches within a single process (~2.0-2.2x faster than MPS alone).

Gracefully disabled on non-macOS hosts, when `ZEROBERRY_NO_ANE=1` is set, or if
`build/libcoreml_ane.dylib` / `coremltools` is unavailable.
"""

from __future__ import annotations

import ctypes
import hashlib
import inspect
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import warnings
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_LIB_LOCK = threading.Lock()
_LIB_HANDLE: ctypes.CDLL | None = None

_CACHE_VERSION = "v2"
_DEFAULT_BS = 8
_COMPUTE_UNIT_CPU_AND_NE = 2


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _cache_dir() -> Path:
    base = Path(os.environ.get("ZEROBERRY_COREML_CACHE", Path.home() / ".cache" / "zeroberry" / "coreml"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def _get_ane_lib() -> ctypes.CDLL | None:
    global _LIB_HANDLE
    if sys.platform != "darwin":
        return None
    if os.environ.get("ZEROBERRY_NO_ANE", "").strip().lower() in ("1", "true", "yes"):
        return None
    with _LIB_LOCK:
        if _LIB_HANDLE is not None:
            return _LIB_HANDLE
        dylib = _repo_root() / "build" / "libcoreml_ane.dylib"
        if not dylib.is_file():
            return None
        try:
            lib = ctypes.CDLL(str(dylib))
            lib.cmane_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
            lib.cmane_load.restype = ctypes.c_void_p
            lib.cmane_free.argtypes = [ctypes.c_void_p]
            lib.cmane_free.restype = None
            lib.cmane_predict_as_batches.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.cmane_predict_as_batches.restype = ctypes.c_int
            lib.cmane_predict_as_sparse_batches.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.cmane_predict_as_sparse_batches.restype = ctypes.c_int
            lib.cmane_predict_q_trunk_batches.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.cmane_predict_q_trunk_batches.restype = ctypes.c_int
            if hasattr(lib, "cmane_predict_eg0_batches"):
                lib.cmane_predict_eg0_batches.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                lib.cmane_predict_eg0_batches.restype = ctypes.c_int
            _LIB_HANDLE = lib
        except (OSError, AttributeError):
            return None
        return _LIB_HANDLE


def is_ane_available() -> bool:
    return _get_ane_lib() is not None


def _hash_module_weights(mod: nn.Module, tag: str, export_cls: type[nn.Module]) -> str:
    h = hashlib.sha256()
    h.update(f"{_CACHE_VERSION}:{tag}".encode("utf-8"))
    # Hash export-graph source so changes to ANE layout/ops invalidate stale .mlmodelc caches
    for cls in (_LayerNormANE, _ANETransformerBlock, _ANETransformerBlockSparse, export_cls):
        try:
            h.update(inspect.getsource(cls).encode("utf-8"))
        except OSError:
            pass
    for k in sorted(mod.state_dict().keys()):
        t = mod.state_dict()[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        # Hash raw float32 bytes for stable key independent of current device/half cast
        h.update(t.float().numpy().tobytes())
    return h.hexdigest()[:16]


def _linear_to_conv1x1(lin: nn.Linear) -> nn.Conv2d:
    conv = nn.Conv2d(lin.in_features, lin.out_features, kernel_size=1, bias=(lin.bias is not None))
    with torch.no_grad():
        conv.weight.copy_(lin.weight.detach().float().view(lin.out_features, lin.in_features, 1, 1))
        if lin.bias is not None:
            conv.bias.copy_(lin.bias.detach().float())
    return conv


class _LayerNormANE(nn.Module):
    """Exact channel-dim LayerNorm for ANE channels-first `[B, C, 1, S]` tensors."""

    def __init__(self, ln: nn.LayerNorm) -> None:
        super().__init__()
        c = ln.normalized_shape[0]
        self.eps = float(ln.eps)
        self.weight = nn.Parameter(ln.weight.detach().float().clone().view(1, c, 1, 1))
        self.bias = nn.Parameter(ln.bias.detach().float().clone().view(1, c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        diff = x - mean
        var = (diff * diff).mean(dim=1, keepdim=True)
        return diff * torch.rsqrt(var + self.eps) * self.weight + self.bias


class _ANETransformerBlock(nn.Module):
    """Exact copy of `_PreLNTransformerBlock` in Apple's ANE `[B, C, 1, S]` Conv2d layout."""

    def __init__(self, blk: nn.Module) -> None:
        super().__init__()
        self.d_model = int(blk.d_model)
        self.head_dim = int(blk.head_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.ln1 = _LayerNormANE(blk.ln1)
        # Fused 3*d 1x1 conv stays in ANE SRAM and wins ~6% for small d_model<=160 (AS-4L160),
        # while separate Q/K/V convs avoid SRAM spills for d_model>=192 (Q-4L192, AS-10L256).
        self.fused_qkv = self.d_model <= 160
        if self.fused_qkv:
            self.qkv_proj: nn.Conv2d | None = _linear_to_conv1x1(blk.qkv)
            self.q_proj: nn.Conv2d | None = None
            self.k_proj: nn.Conv2d | None = None
            self.v_proj: nn.Conv2d | None = None
        else:
            wq, wk, wv = blk.qkv.weight.detach().float().chunk(3, dim=0)
            bq, bk, bv = blk.qkv.bias.detach().float().chunk(3, dim=0)
            self.qkv_proj = None
            self.q_proj = nn.Conv2d(self.d_model, self.d_model, 1)
            self.k_proj = nn.Conv2d(self.d_model, self.d_model, 1)
            self.v_proj = nn.Conv2d(self.d_model, self.d_model, 1)
            with torch.no_grad():
                self.q_proj.weight.copy_(wq.view(self.d_model, self.d_model, 1, 1))
                self.q_proj.bias.copy_(bq)
                self.k_proj.weight.copy_(wk.view(self.d_model, self.d_model, 1, 1))
                self.k_proj.bias.copy_(bk)
                self.v_proj.weight.copy_(wv.view(self.d_model, self.d_model, 1, 1))
                self.v_proj.bias.copy_(bv)
        self.out_proj = _linear_to_conv1x1(blk.proj)
        self.ln2 = _LayerNormANE(blk.ln2)
        self.fc1 = _linear_to_conv1x1(blk.fc1)
        self.fc2 = _linear_to_conv1x1(blk.fc2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        if self.qkv_proj is not None:
            q, k, v = self.qkv_proj(h).split(self.d_model, dim=1)
        else:
            assert self.q_proj is not None and self.k_proj is not None and self.v_proj is not None
            q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        outs = []
        for qi, ki, vi in zip(
            torch.split(q, self.head_dim, dim=1),
            torch.split(k, self.head_dim, dim=1),
            torch.split(v, self.head_dim, dim=1),
        ):
            w = torch.softmax(
                torch.matmul(qi.squeeze(2).transpose(1, 2), ki.squeeze(2)) * self.scale, dim=-1
            )
            outs.append(torch.matmul(w, vi.squeeze(2).transpose(1, 2)).transpose(1, 2).unsqueeze(2))
        x = x + self.out_proj(torch.cat(outs, dim=1))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class _ANETransformerBlockSparse(nn.Module):
    """Exact Q=35 sparse-readout final Transformer block for ANE `[B, C, 1, S]` layout."""

    def __init__(self, blk: nn.Module) -> None:
        super().__init__()
        self.d_model = int(blk.d_model)
        self.head_dim = int(blk.head_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.ln1 = _LayerNormANE(blk.ln1)
        wq, wk, wv = blk.qkv.weight.detach().float().chunk(3, dim=0)
        bq, bk, bv = blk.qkv.bias.detach().float().chunk(3, dim=0)
        self.q_proj = nn.Conv2d(self.d_model, self.d_model, 1)
        self.k_proj = nn.Conv2d(self.d_model, self.d_model, 1)
        self.v_proj = nn.Conv2d(self.d_model, self.d_model, 1)
        with torch.no_grad():
            self.q_proj.weight.copy_(wq.view(self.d_model, self.d_model, 1, 1))
            self.q_proj.bias.copy_(bq)
            self.k_proj.weight.copy_(wk.view(self.d_model, self.d_model, 1, 1))
            self.k_proj.bias.copy_(bk)
            self.v_proj.weight.copy_(wv.view(self.d_model, self.d_model, 1, 1))
            self.v_proj.bias.copy_(bv)
        self.out_proj = _linear_to_conv1x1(blk.proj)
        self.ln2 = _LayerNormANE(blk.ln2)
        self.fc1 = _linear_to_conv1x1(blk.fc1)
        self.fc2 = _linear_to_conv1x1(blk.fc2)

    def forward(self, x: torch.Tensor, x_q: torch.Tensor) -> torch.Tensor:
        h_kv = self.ln1(x)
        h_q = self.ln1(x_q)
        q = self.q_proj(h_q)
        k = self.k_proj(h_kv)
        v = self.v_proj(h_kv)
        outs = []
        for qi, ki, vi in zip(
            torch.split(q, self.head_dim, dim=1),
            torch.split(k, self.head_dim, dim=1),
            torch.split(v, self.head_dim, dim=1),
        ):
            w = torch.softmax(
                torch.matmul(qi.squeeze(2).transpose(1, 2), ki.squeeze(2)) * self.scale, dim=-1
            )
            outs.append(torch.matmul(w, vi.squeeze(2).transpose(1, 2)).transpose(1, 2).unsqueeze(2))
        x_q = x_q + self.out_proj(torch.cat(outs, dim=1))
        x_q = x_q + self.fc2(F.gelu(self.fc1(self.ln2(x_q))))
        return x_q


class _ANEAfterStateCore(nn.Module):
    def __init__(self, as_net: Any) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_ANETransformerBlock(b) for b in as_net.blocks])
        self.trunk_ln = _LayerNormANE(as_net.trunk_ln)
        self.head_fc1 = _linear_to_conv1x1(as_net.head_fc1)
        self.head_ln1 = _LayerNormANE(as_net.head_ln1)
        self.head_fc2 = _linear_to_conv1x1(as_net.head_fc2)
        self.head_ln2 = _LayerNormANE(as_net.head_ln2)
        self.wdl_head = _linear_to_conv1x1(as_net.wdl_head)
        self.spread_head = _linear_to_conv1x1(as_net.spread_head)

    def forward(
        self,
        tokens: torch.Tensor,   # [B, D, 1, 253]
        leave_w: torch.Tensor,  # [B, 27, 1]
        np_w: torch.Tensor,     # [B, 225, 1]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = tokens
        for blk in self.blocks:
            x = blk(x)
        x = self.trunk_ln(x)
        c_o = x[:, :, :, 0:1]
        lp = torch.matmul(x[:, :, 0, 226:253], leave_w).unsqueeze(2)
        np_p = torch.matmul(x[:, :, 0, 1:226], np_w).unsqueeze(2)
        h = F.gelu(self.head_ln1(self.head_fc1(torch.cat([c_o, lp, np_p], dim=1))))
        h = F.gelu(self.head_ln2(self.head_fc2(h)))
        wdl = self.wdl_head(h).squeeze(3).squeeze(2)
        sp_raw = self.spread_head(h).squeeze(3).squeeze(2).squeeze(1)
        return wdl, sp_raw


class _ANEAfterStateCoreSparse(nn.Module):
    """Exact Q=35 sparse-readout ANE core: queries only CLS(1) + tiles(27) + newly_placed(<=7) on last block."""

    def __init__(self, as_net: Any) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_ANETransformerBlock(b) for b in as_net.blocks[:-1]])
        self.last_block = _ANETransformerBlockSparse(as_net.blocks[-1])
        self.trunk_ln = _LayerNormANE(as_net.trunk_ln)
        self.head_fc1 = _linear_to_conv1x1(as_net.head_fc1)
        self.head_ln1 = _LayerNormANE(as_net.head_ln1)
        self.head_fc2 = _linear_to_conv1x1(as_net.head_fc2)
        self.head_ln2 = _LayerNormANE(as_net.head_ln2)
        self.wdl_head = _linear_to_conv1x1(as_net.wdl_head)
        self.spread_head = _linear_to_conv1x1(as_net.spread_head)

    def forward(
        self,
        tokens: torch.Tensor,   # [B, D, 1, 253]
        leave_w: torch.Tensor,  # [B, 27, 1]
        np_sel: torch.Tensor,   # [B, 225, 7]
        np_w7: torch.Tensor,    # [B, 7, 1]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = tokens
        for blk in self.blocks:
            x = blk(x)
        x_np = torch.matmul(x[:, :, 0, 1:226], np_sel).unsqueeze(2)
        x_q = torch.cat([x[:, :, :, 0:1], x[:, :, :, 226:253], x_np], dim=3)
        x_q = self.last_block(x, x_q)
        x_q = self.trunk_ln(x_q)
        c_o = x_q[:, :, :, 0:1]
        lp = torch.matmul(x_q[:, :, 0, 1:28], leave_w).unsqueeze(2)
        np_p = torch.matmul(x_q[:, :, 0, 28:35], np_w7).unsqueeze(2)
        h = F.gelu(self.head_ln1(self.head_fc1(torch.cat([c_o, lp, np_p], dim=1))))
        h = F.gelu(self.head_ln2(self.head_fc2(h)))
        wdl = self.wdl_head(h).squeeze(3).squeeze(2)
        sp_raw = self.spread_head(h).squeeze(3).squeeze(2).squeeze(1)
        return wdl, sp_raw


class _ANEQTrunkCore(nn.Module):
    def __init__(self, qnet: Any) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_ANETransformerBlock(b) for b in qnet.blocks])
        self.trunk_ln = _LayerNormANE(qnet.trunk_ln)
        self.q_cls_fc1 = _linear_to_conv1x1(qnet.q_cls_fc1)
        self.sq_q_proj = _linear_to_conv1x1(qnet.sq_q_proj)
        self.tile_ctx_proj = _linear_to_conv1x1(qnet.tile_ctx_proj)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = tokens
        for blk in self.blocks:
            x = blk(x)
        x = self.trunk_ln(x)
        cls_h = self.q_cls_fc1(x[:, :, :, 0:1]).squeeze(3).squeeze(2)
        sq_q = self.sq_q_proj(x[:, :, :, 1:226]).squeeze(2).transpose(1, 2)
        tile_ctx = self.tile_ctx_proj(x[:, :, :, 226:253]).squeeze(2).transpose(1, 2)
        return cls_h, sq_q, tile_ctx


class _ANEEG0CoreSparse(nn.Module):
    """Exact Q=28 sparse-readout ANE core for `ZeroberryEG0Net` (CLS + 27 tiles on last block)."""

    def __init__(self, eg0_net: Any) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_ANETransformerBlock(b) for b in eg0_net.blocks[:-1]])
        self.last_block = _ANETransformerBlockSparse(eg0_net.blocks[-1])
        self.trunk_ln = _LayerNormANE(eg0_net.trunk_ln)
        self.head_fc1 = _linear_to_conv1x1(eg0_net.head_fc1)
        self.head_ln1 = _LayerNormANE(eg0_net.head_ln1)
        self.head_fc2 = _linear_to_conv1x1(eg0_net.head_fc2)
        self.head_ln2 = _LayerNormANE(eg0_net.head_ln2)
        head = eg0_net.delta_head if eg0_net.config.mode == "delta" else eg0_net.wdl_head
        assert head is not None
        self.out_head = _linear_to_conv1x1(head)

    def forward(
        self,
        tokens: torch.Tensor,   # [B, D, 1, 253]
        opp_w: torch.Tensor,    # [B, 27, 1]
        mover_w: torch.Tensor,  # [B, 27, 1]
    ) -> torch.Tensor:
        x = tokens
        for blk in self.blocks:
            x = blk(x)
        x_q = torch.cat([x[:, :, :, 0:1], x[:, :, :, 226:253]], dim=3)
        x_q = self.last_block(x, x_q)
        x_q = self.trunk_ln(x_q)
        c_o = x_q[:, :, :, 0:1]
        op = torch.matmul(x_q[:, :, 0, 1:28], opp_w).unsqueeze(2)
        mp = torch.matmul(x_q[:, :, 0, 1:28], mover_w).unsqueeze(2)
        h = F.gelu(self.head_ln1(self.head_fc1(torch.cat([c_o, op, mp], dim=1))))
        h = F.gelu(self.head_ln2(self.head_fc2(h)))
        return self.out_head(h).squeeze(3).squeeze(2)


def _compile_and_cache_mlmodelc(
    core: nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    ct_inputs: list[Any],
    ct_outputs: list[Any],
    cache_path: Path,
) -> Path | None:
    if cache_path.is_dir():
        return cache_path
    try:
        import coremltools as ct
    except ImportError:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.inference_mode():
            exported = torch.export.export(core.cpu().eval(), example_inputs).run_decompositions({})
        ml = ct.convert(
            exported,
            inputs=ct_inputs,
            outputs=ct_outputs,
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=ct.target.macOS15,
        )
        compiled_src = Path(ml.get_compiled_model_path())
        tmp_dst = Path(tempfile.mkdtemp(dir=str(cache_path.parent), prefix=cache_path.name + ".tmp."))
        try:
            shutil.copytree(compiled_src, tmp_dst, dirs_exist_ok=True)
            try:
                tmp_dst.rename(cache_path)
            except OSError:
                # Another process populated the cache concurrently.
                if not cache_path.is_dir():
                    raise
                shutil.rmtree(tmp_dst, ignore_errors=True)
        except Exception:
            shutil.rmtree(tmp_dst, ignore_errors=True)
            raise
    return cache_path


class ANEAfterStateRunner:
    """GIL-releasing CoreML ANE runner for `ZeroberryASNet` Transformer trunk + readout."""

    def __init__(self, as_net: Any, bs: int = _DEFAULT_BS) -> None:
        self._lib = _get_ane_lib()
        self._handle: int | None = None
        self._lock = threading.Lock()
        self.bs = int(bs)
        self.d_model = int(as_net.config.d_model)
        self.residual_spread = bool(as_net.config.residual_spread)
        self.sparse_q35 = False
        if self._lib is None or bool(as_net.config.use_opp_rack):
            return

        self.sparse_q35 = len(as_net.blocks) >= 1
        export_cls = _ANEAfterStateCoreSparse if self.sparse_q35 else _ANEAfterStateCore
        tag_suffix = "q35" if self.sparse_q35 else "dense"
        key = _hash_module_weights(
            as_net, f"as_{self.d_model}_{len(as_net.blocks)}L_{tag_suffix}_bs{self.bs}", export_cls
        )
        cache_path = _cache_dir() / f"as_{len(as_net.blocks)}L{self.d_model}_{tag_suffix}_{key}_bs{self.bs}.mlmodelc"

        def _build_cache() -> bool:
            try:
                import coremltools as ct
            except ImportError:
                return False
            if self.sparse_q35:
                core: nn.Module = _ANEAfterStateCoreSparse(as_net)
                ex: tuple[torch.Tensor, ...] = (
                    torch.randn(self.bs, self.d_model, 1, 253),
                    torch.full((self.bs, 27, 1), 1.0 / 27.0),
                    torch.zeros(self.bs, 225, 7),
                    torch.zeros(self.bs, 7, 1),
                )
                ct_in = [
                    ct.TensorType(name="tokens", shape=(self.bs, self.d_model, 1, 253), dtype=np.float16),
                    ct.TensorType(name="leave_w", shape=(self.bs, 27, 1), dtype=np.float16),
                    ct.TensorType(name="np_sel", shape=(self.bs, 225, 7), dtype=np.float16),
                    ct.TensorType(name="np_w7", shape=(self.bs, 7, 1), dtype=np.float16),
                ]
            else:
                core = _ANEAfterStateCore(as_net)
                ex = (
                    torch.randn(self.bs, self.d_model, 1, 253),
                    torch.full((self.bs, 27, 1), 1.0 / 27.0),
                    torch.full((self.bs, 225, 1), 1.0 / 225.0),
                )
                ct_in = [
                    ct.TensorType(name="tokens", shape=(self.bs, self.d_model, 1, 253), dtype=np.float16),
                    ct.TensorType(name="leave_w", shape=(self.bs, 27, 1), dtype=np.float16),
                    ct.TensorType(name="np_w", shape=(self.bs, 225, 1), dtype=np.float16),
                ]
            return (
                _compile_and_cache_mlmodelc(
                    core=core,
                    example_inputs=ex,
                    ct_inputs=ct_in,
                    ct_outputs=[
                        ct.TensorType(name="wdl", dtype=np.float32),
                        ct.TensorType(name="sp_raw", dtype=np.float32),
                    ],
                    cache_path=cache_path,
                )
                is not None
            )

        existed = cache_path.is_dir()
        if not existed and not _build_cache():
            return
        h = self._lib.cmane_load(str(cache_path).encode("utf-8"), _COMPUTE_UNIT_CPU_AND_NE)
        if not h and existed:
            warnings.warn(f"Failed to load cached ANE model {cache_path}; rebuilding once.", RuntimeWarning)
            shutil.rmtree(cache_path, ignore_errors=True)
            if _build_cache():
                h = self._lib.cmane_load(str(cache_path).encode("utf-8"), _COMPUTE_UNIT_CPU_AND_NE)
        if h:
            self._handle = h
        else:
            warnings.warn(f"ANE runner disabled for {cache_path.name}; falling back to MPS.", RuntimeWarning)

    @property
    def ready(self) -> bool:
        return self._handle is not None and self._lib is not None

    def predict_batches(
        self,
        tokens_np: np.ndarray,   # [N, D, 1, 253] float16 C-contiguous, N % bs == 0
        leave_w_np: np.ndarray,  # [N, 27, 1] float16 C-contiguous
        np_w_np: np.ndarray,     # [N, 225, 1] float16 C-contiguous
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.sparse_q35:
            raise ValueError("predict_batches called on sparse_q35 runner; use predict_sparse_batches")
        if tokens_np.ndim != 4 or tokens_np.shape[1:] != (self.d_model, 1, 253):
            raise ValueError(f"Expected tokens shape (N, {self.d_model}, 1, 253), got {tokens_np.shape}")
        n = int(tokens_np.shape[0])
        if n <= 0 or (n % self.bs) != 0:
            raise ValueError(f"Expected N > 0 divisible by bs={self.bs}, got N={n}")
        if leave_w_np.shape != (n, 27, 1) or np_w_np.shape != (n, 225, 1):
            raise ValueError(f"Mismatched weight shapes: leave_w={leave_w_np.shape}, np_w={np_w_np.shape}, N={n}")
        tokens_np = np.ascontiguousarray(tokens_np, dtype=np.float16)
        leave_w_np = np.ascontiguousarray(leave_w_np, dtype=np.float16)
        np_w_np = np.ascontiguousarray(np_w_np, dtype=np.float16)
        nb = n // self.bs
        out_wdl = np.empty((n, 3), dtype=np.float32)
        out_sp = np.empty((n,), dtype=np.float32)
        with self._lock:
            if self._handle is None or self._lib is None:
                raise RuntimeError("ANEAfterStateRunner is closed")
            rc = self._lib.cmane_predict_as_batches(
                self._handle,
                nb,
                self.bs,
                self.d_model,
                tokens_np.ctypes.data,
                leave_w_np.ctypes.data,
                np_w_np.ctypes.data,
                out_wdl.ctypes.data,
                out_sp.ctypes.data,
            )
        if rc != 0:
            raise RuntimeError(f"cmane_predict_as_batches failed with rc={rc}")
        return out_wdl, out_sp

    def predict_sparse_batches(
        self,
        tokens_np: np.ndarray,   # [N, D, 1, 253] float16 C-contiguous, N % bs == 0
        leave_w_np: np.ndarray,  # [N, 27, 1] float16 C-contiguous
        np_sel_np: np.ndarray,   # [N, 225, 7] float16 C-contiguous
        np_w7_np: np.ndarray,    # [N, 7, 1] float16 C-contiguous
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.sparse_q35:
            raise ValueError("predict_sparse_batches called on dense runner; use predict_batches")
        if tokens_np.ndim != 4 or tokens_np.shape[1:] != (self.d_model, 1, 253):
            raise ValueError(f"Expected tokens shape (N, {self.d_model}, 1, 253), got {tokens_np.shape}")
        n = int(tokens_np.shape[0])
        if n <= 0 or (n % self.bs) != 0:
            raise ValueError(f"Expected N > 0 divisible by bs={self.bs}, got N={n}")
        if (
            leave_w_np.shape != (n, 27, 1)
            or np_sel_np.shape != (n, 225, 7)
            or np_w7_np.shape != (n, 7, 1)
        ):
            raise ValueError(
                f"Mismatched sparse shapes: leave_w={leave_w_np.shape}, np_sel={np_sel_np.shape}, np_w7={np_w7_np.shape}, N={n}"
            )
        tokens_np = np.ascontiguousarray(tokens_np, dtype=np.float16)
        leave_w_np = np.ascontiguousarray(leave_w_np, dtype=np.float16)
        np_sel_np = np.ascontiguousarray(np_sel_np, dtype=np.float16)
        np_w7_np = np.ascontiguousarray(np_w7_np, dtype=np.float16)
        nb = n // self.bs
        out_wdl = np.empty((n, 3), dtype=np.float32)
        out_sp = np.empty((n,), dtype=np.float32)
        with self._lock:
            if self._handle is None or self._lib is None:
                raise RuntimeError("ANEAfterStateRunner is closed")
            rc = self._lib.cmane_predict_as_sparse_batches(
                self._handle,
                nb,
                self.bs,
                self.d_model,
                tokens_np.ctypes.data,
                leave_w_np.ctypes.data,
                np_sel_np.ctypes.data,
                np_w7_np.ctypes.data,
                out_wdl.ctypes.data,
                out_sp.ctypes.data,
            )
        if rc != 0:
            raise RuntimeError(f"cmane_predict_as_sparse_batches failed with rc={rc}")
        return out_wdl, out_sp

    def close(self) -> None:
        with self._lock:
            if self._handle is not None and self._lib is not None:
                self._lib.cmane_free(self._handle)
                self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ANEQTrunkRunner:
    """GIL-releasing CoreML ANE runner for `ZeroberryQNet` Transformer trunk."""

    def __init__(self, qnet: Any, bs: int = _DEFAULT_BS) -> None:
        self._lib = _get_ane_lib()
        self._handle: int | None = None
        self._lock = threading.Lock()
        self.bs = int(bs)
        self.d_model = int(qnet.config.d_model)
        self.d_q_hidden = int(qnet.config.d_q_hidden)
        self.d_sq_proj = int(qnet.config.d_sq_proj)
        self.d_leave_ctx = int(qnet.config.d_leave_ctx)
        if self._lib is None or bool(qnet.config.use_move_perimeter):
            return

        key = _hash_module_weights(
            qnet, f"q_{self.d_model}_{len(qnet.blocks)}L_bs{self.bs}", _ANEQTrunkCore
        )
        cache_path = _cache_dir() / f"q_{len(qnet.blocks)}L{self.d_model}_{key}_bs{self.bs}.mlmodelc"

        def _build_cache() -> bool:
            try:
                import coremltools as ct
            except ImportError:
                return False
            core = _ANEQTrunkCore(qnet)
            ex = (torch.randn(self.bs, self.d_model, 1, 253),)
            return (
                _compile_and_cache_mlmodelc(
                    core=core,
                    example_inputs=ex,
                    ct_inputs=[
                        ct.TensorType(name="tokens", shape=(self.bs, self.d_model, 1, 253), dtype=np.float16),
                    ],
                    ct_outputs=[
                        ct.TensorType(name="cls_h", dtype=np.float16),
                        ct.TensorType(name="sq_q", dtype=np.float16),
                        ct.TensorType(name="tile_ctx", dtype=np.float16),
                    ],
                    cache_path=cache_path,
                )
                is not None
            )

        existed = cache_path.is_dir()
        if not existed and not _build_cache():
            return
        h = self._lib.cmane_load(str(cache_path).encode("utf-8"), _COMPUTE_UNIT_CPU_AND_NE)
        if not h and existed:
            warnings.warn(f"Failed to load cached ANE model {cache_path}; rebuilding once.", RuntimeWarning)
            shutil.rmtree(cache_path, ignore_errors=True)
            if _build_cache():
                h = self._lib.cmane_load(str(cache_path).encode("utf-8"), _COMPUTE_UNIT_CPU_AND_NE)
        if h:
            self._handle = h
        else:
            warnings.warn(f"ANE runner disabled for {cache_path.name}; falling back to MPS.", RuntimeWarning)

    @property
    def ready(self) -> bool:
        return self._handle is not None and self._lib is not None

    def predict_batches(
        self,
        tokens_np: np.ndarray,  # [N, D, 1, 253] float16 C-contiguous, N % bs == 0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if tokens_np.ndim != 4 or tokens_np.shape[1:] != (self.d_model, 1, 253):
            raise ValueError(f"Expected tokens shape (N, {self.d_model}, 1, 253), got {tokens_np.shape}")
        n = int(tokens_np.shape[0])
        if n <= 0 or (n % self.bs) != 0:
            raise ValueError(f"Expected N > 0 divisible by bs={self.bs}, got N={n}")
        tokens_np = np.ascontiguousarray(tokens_np, dtype=np.float16)
        nb = n // self.bs
        out_cls = np.empty((n, self.d_q_hidden), dtype=np.float16)
        out_sq = np.empty((n, 225, self.d_sq_proj), dtype=np.float16)
        out_tile = np.empty((n, 27, self.d_leave_ctx), dtype=np.float16)
        with self._lock:
            if self._handle is None or self._lib is None:
                raise RuntimeError("ANEQTrunkRunner is closed")
            rc = self._lib.cmane_predict_q_trunk_batches(
                self._handle,
                nb,
                self.bs,
                self.d_model,
                self.d_q_hidden,
                self.d_sq_proj,
                self.d_leave_ctx,
                tokens_np.ctypes.data,
                out_cls.ctypes.data,
                out_sq.ctypes.data,
                out_tile.ctypes.data,
            )
        if rc != 0:
            raise RuntimeError(f"cmane_predict_q_trunk_batches failed with rc={rc}")
        return out_cls, out_sq, out_tile

    def close(self) -> None:
        with self._lock:
            if self._handle is not None and self._lib is not None:
                self._lib.cmane_free(self._handle)
                self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ANEEG0Runner:
    """GIL-releasing CoreML ANE runner for `ZeroberryEG0Net` sparse Q=28 trunk + readout."""

    def __init__(self, eg0_net: Any, bs: int = _DEFAULT_BS) -> None:
        self._lib = _get_ane_lib()
        self._handle: int | None = None
        self._lock = threading.Lock()
        self.bs = int(bs)
        self.d_model = int(eg0_net.config.d_model)
        self.mode = str(eg0_net.config.mode)
        head = eg0_net.delta_head if self.mode == "delta" else eg0_net.wdl_head
        self.out_dim = int(head.out_features) if head is not None else 0
        if (
            self._lib is None
            or not hasattr(self._lib, "cmane_predict_eg0_batches")
            or len(eg0_net.blocks) < 1
            or self.out_dim <= 0
        ):
            return

        key = _hash_module_weights(
            eg0_net,
            f"eg0_{self.mode}_{self.d_model}_{len(eg0_net.blocks)}L_q28_bs{self.bs}",
            _ANEEG0CoreSparse,
        )
        cache_path = (
            _cache_dir()
            / f"eg0_{self.mode}_{len(eg0_net.blocks)}L{self.d_model}_q28_{key}_bs{self.bs}.mlmodelc"
        )

        def _build_cache() -> bool:
            try:
                import coremltools as ct
            except ImportError:
                return False
            core = _ANEEG0CoreSparse(eg0_net)
            ex = (
                torch.randn(self.bs, self.d_model, 1, 253),
                torch.full((self.bs, 27, 1), 1.0 / 27.0),
                torch.full((self.bs, 27, 1), 1.0 / 27.0),
            )
            return (
                _compile_and_cache_mlmodelc(
                    core=core,
                    example_inputs=ex,
                    ct_inputs=[
                        ct.TensorType(name="tokens", shape=(self.bs, self.d_model, 1, 253), dtype=np.float16),
                        ct.TensorType(name="opp_w", shape=(self.bs, 27, 1), dtype=np.float16),
                        ct.TensorType(name="mover_w", shape=(self.bs, 27, 1), dtype=np.float16),
                    ],
                    ct_outputs=[
                        ct.TensorType(name="logits", dtype=np.float32),
                    ],
                    cache_path=cache_path,
                )
                is not None
            )

        existed = cache_path.is_dir()
        if not existed and not _build_cache():
            return
        h = self._lib.cmane_load(str(cache_path).encode("utf-8"), _COMPUTE_UNIT_CPU_AND_NE)
        if not h and existed:
            warnings.warn(f"Failed to load cached ANE model {cache_path}; rebuilding once.", RuntimeWarning)
            shutil.rmtree(cache_path, ignore_errors=True)
            if _build_cache():
                h = self._lib.cmane_load(str(cache_path).encode("utf-8"), _COMPUTE_UNIT_CPU_AND_NE)
        if h:
            self._handle = h
        else:
            warnings.warn(f"ANE runner disabled for {cache_path.name}; falling back to MPS.", RuntimeWarning)

    @property
    def ready(self) -> bool:
        return self._handle is not None and self._lib is not None

    def predict_batches(
        self,
        tokens_np: np.ndarray,   # [N, D, 1, 253] float16 C-contiguous, N % bs == 0
        opp_w_np: np.ndarray,    # [N, 27, 1] float16 C-contiguous
        mover_w_np: np.ndarray,  # [N, 27, 1] float16 C-contiguous
    ) -> np.ndarray:
        if tokens_np.ndim != 4 or tokens_np.shape[1:] != (self.d_model, 1, 253):
            raise ValueError(f"Expected tokens shape (N, {self.d_model}, 1, 253), got {tokens_np.shape}")
        n = int(tokens_np.shape[0])
        if n <= 0 or (n % self.bs) != 0:
            raise ValueError(f"Expected N > 0 divisible by bs={self.bs}, got N={n}")
        if opp_w_np.shape != (n, 27, 1) or mover_w_np.shape != (n, 27, 1):
            raise ValueError(
                f"Mismatched rack weight shapes: opp_w={opp_w_np.shape}, mover_w={mover_w_np.shape}, N={n}"
            )
        tokens_np = np.ascontiguousarray(tokens_np, dtype=np.float16)
        opp_w_np = np.ascontiguousarray(opp_w_np, dtype=np.float16)
        mover_w_np = np.ascontiguousarray(mover_w_np, dtype=np.float16)
        nb = n // self.bs
        out_logits = np.empty((n, self.out_dim), dtype=np.float32)
        with self._lock:
            if self._handle is None or self._lib is None:
                raise RuntimeError("ANEEG0Runner is closed")
            rc = self._lib.cmane_predict_eg0_batches(
                self._handle,
                nb,
                self.bs,
                self.d_model,
                self.out_dim,
                tokens_np.ctypes.data,
                opp_w_np.ctypes.data,
                mover_w_np.ctypes.data,
                out_logits.ctypes.data,
            )
        if rc != 0:
            raise RuntimeError(f"cmane_predict_eg0_batches failed with rc={rc}")
        return out_logits

    def close(self) -> None:
        with self._lock:
            if self._handle is not None and self._lib is not None:
                self._lib.cmane_free(self._handle)
                self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
