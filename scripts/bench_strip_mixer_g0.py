#!/usr/bin/env python3
"""Rung 12 Gate G0 — Zero-Training Hardware Latency-Ceiling Benchmark for Strip Convs / 15x15 Row-Col Mixers.

Follows the Fable + Astra 6.3 G0 design: interleaved steady-state timing across production batch sizes
comparing incumbent Transformer trunks (`4L160` AS and `4L192` Q) against:
  - `embed_only`: fixed embedding + playable_cs overhead floor
  - `4L_global_dense`: incumbent 4L Transformer (dense final block)
  - `4L_global_sparse_last`: incumbent 4L Transformer + exact zero-retraining 15-token final block (AS only)
  - `4L_ffn_only_ceiling`: all attention sublayers deleted (theoretical upper bound on mixer removal)
  - `3L_global`: simple depth-reduction control
  - `4L_half_attn`: half-width global attention (`a = d/2`, unchanged residual `d` & FFN `3d`) — bitter-lesson control
  - `GMMG_rowcol15`: Global -> 15x15 full-line mixer (`M(X)=AX+XA^T`) -> 15x15 mixer -> Global
  - `MMMM_rowcol15`: 4L pure 15x15 full-line mixer ceiling
  - `GMMG_strip_k29`: Global -> depthwise `1x29 + 29x1` strip conv -> strip conv -> Global
  - `MMMM_strip_k29`: 4L pure depthwise `k=29` strip conv ceiling

Works on CUDA (BF16), Apple Silicon MPS (FP16), or CPU (FP32) so M4 and H100 numbers use identical code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import _PreLNTransformerBlock, resolve_amp_dtype


class _HalfWidthAttnBlock(nn.Module):
    """Bitter-lesson control: global attention with internal width a=d/2, unchanged residual d & FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.a = d_model // 2
        self.n_heads = max(1, n_heads // 2)
        self.head_dim = self.a // self.n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * self.a)
        self.proj = nn.Linear(self.a, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        attn = attn.transpose(1, 2).contiguous().view(b, s, self.a)
        x = x + self.proj(attn)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class _FFNOnlyBlock(nn.Module):
    """Theoretical ceiling with attention sublayer completely removed."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class _RowCol15MixerBlock(nn.Module):
    """Exact transpose-equivariant full-line 15x15 per-channel mixer: M(X_c) = A_c X_c + X_c A_c^T."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.A = nn.Parameter(torch.randn(d_model, 15, 15) * (1.0 / 15.0))
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, d = x.shape
        h = self.ln1(x)
        # Board tokens [1:226] -> [B, D, 15, 15]; global tokens (CLS + 27 tiles) keep residual + FFN
        xb = h[:, 1:226, :].transpose(1, 2).contiguous().view(b, d, 15, 15)
        # A X + X A^T (exact transpose equivariance M(X^T) = M(X)^T for arbitrary A)
        y = torch.einsum("dij,bdjk->bdik", self.A, xb) + torch.einsum("bdij,dkj->bdik", xb, self.A)
        yb = y.reshape(b, d, 225).transpose(1, 2)
        mix = torch.cat([torch.zeros_like(x[:, :1, :]), yb, torch.zeros_like(x[:, 226:, :])], dim=1)
        x = x + mix
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class _StripK29Block(nn.Module):
    """Exact transpose-equivariant full-row/col depthwise k=29 strip conv (shared signed kernel w_h = w_v)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.weight = nn.Parameter(torch.randn(d_model, 1, 29) * (1.0 / 15.0))
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, d = x.shape
        h = self.ln1(x)
        xb = h[:, 1:226, :].transpose(1, 2).contiguous().view(b, d, 15, 15)
        w_h = self.weight.unsqueeze(2)  # [D, 1, 1, 29]
        w_v = self.weight.unsqueeze(3)  # [D, 1, 29, 1]
        y = F.conv2d(xb, w_h, padding=(0, 14), groups=d) + F.conv2d(xb, w_v, padding=(14, 0), groups=d)
        yb = y.reshape(b, d, 225).transpose(1, 2)
        mix = torch.cat([torch.zeros_like(x[:, :1, :]), yb, torch.zeros_like(x[:, 226:, :])], dim=1)
        x = x + mix
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _bench_trunk(device: torch.device, d: int, n_heads: int, d_ff: int, batch_sizes: list[int], reps: int, warmup: int) -> dict[str, Any]:
    use_amp, amp_dtype = resolve_amp_dtype(device, use_bf16=True)
    # Use ZeroBerryASNet embed_tokens as realistic embed floor for d=160
    as_net = ZeroBerryASNet(
        AfterstateModelConfig(d_model=d, n_heads=n_heads, n_layers=4, d_ff=d_ff, use_playable_cs=True)
    ).to(device).eval()

    def _G(): return _PreLNTransformerBlock(d, n_heads, d_ff).to(device).eval()
    def _H(): return _HalfWidthAttnBlock(d, n_heads, d_ff).to(device).eval()
    def _F(): return _FFNOnlyBlock(d, d_ff).to(device).eval()
    def _M(): return _RowCol15MixerBlock(d, d_ff).to(device).eval()
    def _S(): return _StripK29Block(d, d_ff).to(device).eval()

    trunks: dict[str, nn.ModuleList] = {
        "4L_global_dense": nn.ModuleList([_G(), _G(), _G(), _G()]),
        "4L_ffn_only_ceil": nn.ModuleList([_F(), _F(), _F(), _F()]),
        "3L_global": nn.ModuleList([_G(), _G(), _G()]),
        "4L_half_attn": nn.ModuleList([_H(), _H(), _H(), _H()]),
        "GMMG_rowcol15": nn.ModuleList([_G(), _M(), _M(), _G()]),
        "MMMM_rowcol15": nn.ModuleList([_M(), _M(), _M(), _M()]),
        "GMMG_strip_k29": nn.ModuleList([_G(), _S(), _S(), _G()]),
        "MMMM_strip_k29": nn.ModuleList([_S(), _S(), _S(), _S()]),
    }

    out: dict[str, Any] = {}
    for B in batch_sizes:
        bt = torch.randint(0, 27, (B, 225), device=device, dtype=torch.uint8)
        bb = torch.zeros((B, 225), device=device, dtype=torch.uint8)
        cs = torch.randint(0, 1000, (B, 225, 2), device=device, dtype=torch.int32)
        csc = torch.zeros((B, 225, 2), device=device, dtype=torch.int16)
        anc = torch.zeros((B, 225, 2), device=device, dtype=torch.uint8)
        np_m = torch.zeros((B, 225), device=device, dtype=torch.uint8); np_m[:, :5] = 1
        lv = torch.zeros((B, 27), device=device, dtype=torch.uint8); lv[:, :4] = 1
        un = torch.ones((B, 27), device=device, dtype=torch.uint8)
        sc = torch.zeros((B, 6), device=device, dtype=torch.int32)
        mt = torch.zeros((B,), device=device, dtype=torch.uint8)
        ms = torch.full((B,), 30, device=device, dtype=torch.int32)
        tp = torch.full((B,), 5, device=device, dtype=torch.uint8)
        bg = torch.zeros((B,), device=device, dtype=torch.uint8)
        inp = (bt, bb, cs, csc, anc, np_m, lv, un, sc, mt, ms, tp, bg)

        with torch.inference_mode(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            x_tok, _, _, _, _ = as_net.embed_tokens(*inp)
            x_tok = x_tok.detach()

            def _run_as_dense():
                as_net.train(); return as_net(*inp)

            def _run_as_sparse():
                as_net.eval(); return as_net(*inp)

            def _run_embed():
                return as_net.embed_tokens(*inp)

            def _make_trunk_fn(ml: nn.ModuleList):
                def _fn():
                    x = x_tok
                    for blk in ml:
                        x = blk(x)
                    return x
                return _fn

            fns: dict[str, Any] = {
                "as_embed_only": _run_embed,
                "as_full_dense": _run_as_dense,
                "as_full_sparse_last": _run_as_sparse,
            }
            for k, ml in trunks.items():
                fns[f"trunk_{k}"] = _make_trunk_fn(ml)

            # Warmup all
            for fn in fns.values():
                for _ in range(warmup):
                    fn()
            _sync(device)

            # Interleaved rounds for zero thermal/clock drift bias!
            times_ms: dict[str, list[float]] = {k: [] for k in fns}
            keys = list(fns.keys())
            for r in range(reps):
                order = keys if (r % 2 == 0) else list(reversed(keys))
                for k in order:
                    _sync(device); t0 = time.perf_counter()
                    fns[k]()
                    _sync(device)
                    times_ms[k].append((time.perf_counter() - t0) * 1e3)

        b_res = {}
        ref_t = float(np.median(times_ms["trunk_4L_global_dense"]))
        ref_as = float(np.median(times_ms["as_full_dense"]))
        for k in keys:
            arr = np.asarray(times_ms[k], dtype=np.float64)
            med = float(np.median(arr))
            sp = (ref_as / med) if k.startswith("as_") else (ref_t / med)
            b_res[k] = {"p50_ms": round(med, 3), "mean_ms": round(float(arr.mean()), 3), "speedup_vs_ref": round(sp, 3)}
        out[str(B)] = b_res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--batches", default="64,128,256,512")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="runs/r12-g0-strip-bench/g0_bench.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    res = {
        "device": str(device),
        "4L160": _bench_trunk(device, 160, 4, 480, batches, args.reps, args.warmup),
        "4L192": _bench_trunk(device, 192, 6, 576, batches, args.reps, args.warmup),
    }

    print(f"\n=== Rung 12 Gate G0 Hardware Latency Benchmark ({device}) ===", flush=True)
    for model_name in ("4L160", "4L192"):
        print(f"\n[{model_name}]", flush=True)
        for B in batches:
            row = res[model_name][str(B)]
            print(f"  B={B:3d}: " + " | ".join(f"{k}={v['p50_ms']:.2f}ms({v['speedup_vs_ref']:.2f}x)" for k, v in row.items()), flush=True)

    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, out_p.open("w"), indent=2)
    print(f"\n[G0] Saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
