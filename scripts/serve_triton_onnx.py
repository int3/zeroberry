#!/usr/bin/env python3
"""Lightweight local KServe v2 (Triton HTTP) server backed by onnxruntime-gpu.

Serves Macondo's ONNX value nets (`macondo-tf`, `macondo-tf-selfplay`, etc.) on
CUDA GPUs using the exact KServe v2 binary-tensor HTTP protocol expected by
`macondo-zig` (`setoption name TritonUrl value http://127.0.0.1:<port>`).

No Docker or NVIDIA Triton container required.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


_ORT_TO_KSERVE_DTYPE = {
    "tensor(float)": "FP32",
    "tensor(float16)": "FP16",
    "tensor(double)": "FP64",
    "tensor(uint8)": "UINT8",
    "tensor(int8)": "INT8",
    "tensor(int32)": "INT32",
    "tensor(int64)": "INT64",
    "tensor(bool)": "BOOL",
}

_KSERVE_TO_NP_DTYPE = {
    "FP32": np.float32,
    "FP16": np.float16,
    "FP64": np.float64,
    "UINT8": np.uint8,
    "INT8": np.int8,
    "INT32": np.int32,
    "INT64": np.int64,
    "BOOL": np.bool_,
}


class ModelPool:
    """Round-robin pool of ONNX Runtime GPU sessions for one model."""

    def __init__(
        self,
        name: str,
        version: str,
        onnx_path: Path,
        gpu_ids: list[int],
        provider: str = "auto",
    ) -> None:
        self.name = name
        self.version = version
        self.onnx_path = onnx_path
        self.sessions: list[ort.InferenceSession] = []
        self.locks: list[threading.Lock] = []

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        avail = set(ort.get_available_providers())
        from concurrent.futures import ThreadPoolExecutor

        def _make_sess(gid: int) -> ort.InferenceSession:
            providers: list[Any]
            if provider == "cpu":
                providers = ["CPUExecutionProvider"]
            elif provider == "coreml":
                providers = [
                    ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
                    "CPUExecutionProvider",
                ]
            elif provider == "cuda" or (provider == "auto" and gid >= 0 and "CUDAExecutionProvider" in avail):
                providers = [
                    ("CUDAExecutionProvider", {"device_id": int(max(0, gid))}),
                    "CPUExecutionProvider",
                ]
            elif provider == "auto" and gid >= 0 and "CoreMLExecutionProvider" in avail:
                providers = [
                    ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
                    "CPUExecutionProvider",
                ]
            else:
                providers = ["CPUExecutionProvider"]
            return ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)

        with ThreadPoolExecutor(max_workers=len(gpu_ids)) as ex:
            self.sessions = list(ex.map(_make_sess, gpu_ids))
        self.locks = [threading.Lock() for _ in gpu_ids]

        self._rr = itertools.count()
        s0 = self.sessions[0]
        self.input_meta = []
        for inp in s0.get_inputs():
            shape = [int(d) if isinstance(d, int) else -1 for d in inp.shape]
            self.input_meta.append({
                "name": inp.name,
                "datatype": _ORT_TO_KSERVE_DTYPE.get(inp.type, "FP32"),
                "shape": shape,
            })
        self.output_meta = []
        for out in s0.get_outputs():
            shape = [int(d) if isinstance(d, int) else -1 for d in out.shape]
            self.output_meta.append({
                "name": out.name,
                # Always cast & serialize outputs as FP32 to match triton.zig's f32 output buffers
                "datatype": "FP32",
                "shape": shape,
            })
        self.output_names = [o["name"] for o in self.output_meta]
        self.total_requests = 0
        self.total_positions = 0

        # Warm up each GPU session once so first live request has no init spike
        dummy = {}
        for meta in self.input_meta:
            sh = [1 if d < 0 else d for d in meta["shape"]]
            dummy[meta["name"]] = np.zeros(sh, dtype=_KSERVE_TO_NP_DTYPE[meta["datatype"]])
        for sess in self.sessions:
            sess.run(None, dummy)

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "versions": [self.version],
            "platform": "onnxruntime_onnx",
            "inputs": self.input_meta,
            "outputs": self.output_meta,
        }

    def infer(self, feeds: dict[str, np.ndarray], requested_outputs: list[str] | None) -> list[tuple[str, np.ndarray]]:
        idx = next(self._rr) % len(self.sessions)
        out_names = requested_outputs if requested_outputs else self.output_names
        with self.locks[idx]:
            results = self.sessions[idx].run(out_names, feeds)
        self.total_requests += 1
        first_arr = next(iter(feeds.values()))
        self.total_positions += int(first_arr.shape[0])
        return list(zip(out_names, results))


def load_model_repo(
    repo_dir: Path,
    gpu_ids: list[int],
    only_models: list[str] | None = None,
    provider: str = "auto",
) -> dict[str, ModelPool]:
    models: dict[str, ModelPool] = {}
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Model repository not found: {repo_dir}")
    for child in sorted(repo_dir.iterdir()):
        if not child.is_dir():
            continue
        name = child.name
        if only_models and name not in only_models:
            continue
        # Find highest numeric version dir containing model.onnx
        ver_dirs = sorted(
            [p for p in child.iterdir() if p.is_dir() and (p / "model.onnx").is_file()],
            key=lambda p: int(p.name) if p.name.isdigit() else 0,
        )
        if not ver_dirs:
            continue
        vdir = ver_dirs[-1]
        t0 = time.perf_counter()
        pool = ModelPool(
            name=name,
            version=vdir.name,
            onnx_path=vdir / "model.onnx",
            gpu_ids=gpu_ids,
            provider=provider,
        )
        dt = time.perf_counter() - t0
        print(
            f"[triton-onnx] Loaded {name} (v{vdir.name}) on gpus={gpu_ids} "
            f"providers={pool.sessions[0].get_providers()} in {dt:.2f}s",
            flush=True,
        )
        models[name] = pool
    if not models:
        raise RuntimeError(f"No ONNX models found under {repo_dir}")
    return models


def make_handler(models: dict[str, ModelPool]) -> type[BaseHTTPRequestHandler]:
    class KServeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, format: str, *args: Any) -> None:
            # Quiet per-request logging for high throughput
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _parse_model_path(self) -> tuple[str | None, str | None, str]:
            # /v2/models/<name>[/versions/<ver>][/(infer|ready)]
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            if len(parts) < 3 or parts[0] != "v2" or parts[1] != "models":
                return None, None, ""
            name = parts[2]
            action = ""
            rest = parts[3:]
            if rest and rest[-1] in ("infer", "ready"):
                action = rest[-1]
                rest = rest[:-1]
            ver = None
            if len(rest) == 2 and rest[0] == "versions":
                ver = rest[1]
            elif len(rest) != 0:
                return None, None, ""
            return name, ver, action

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/v2/health/ready", "/v2/health/live"):
                self._send_json(200, {"status": "ready"})
                return
            if path == "/v2/stats":
                stats = {
                    k: {"requests": v.total_requests, "positions": v.total_positions}
                    for k, v in models.items()
                }
                self._send_json(200, stats)
                return
            name, _ver, action = self._parse_model_path()
            if name is None or action == "infer":
                self._send_json(404, {"error": f"Unknown endpoint: {path}"})
                return
            pool = models.get(name)
            if pool is None:
                self._send_json(404, {"error": f"Model not found: {name}"})
                return
            if action == "ready":
                self._send_json(200, {"status": "ready"})
                return
            self._send_json(200, pool.metadata_dict())

        def do_POST(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""

            name, _ver, action = self._parse_model_path()
            if name is None or action != "infer":
                self._send_json(404, {"error": f"Unknown POST endpoint: {self.path}"})
                return
            pool = models.get(name)
            if pool is None:
                self._send_json(404, {"error": f"Model not found: {name}"})
                return

            if self.headers.get("Content-Encoding", "").lower() in ("gzip", "x-gzip"):
                raw_body = gzip.decompress(raw_body)

            hlen_hdr = self.headers.get("Inference-Header-Content-Length")
            try:
                if hlen_hdr is not None:
                    hlen = int(hlen_hdr)
                    req = json.loads(raw_body[:hlen].decode("utf-8"))
                    bin_buf = memoryview(raw_body)[hlen:]
                else:
                    req = json.loads(raw_body.decode("utf-8"))
                    bin_buf = memoryview(b"")

                feeds: dict[str, np.ndarray] = {}
                offset = 0
                for inp in req["inputs"]:
                    iname = inp["name"]
                    dtype = _KSERVE_TO_NP_DTYPE[inp["datatype"]]
                    shape = tuple(int(d) for d in inp["shape"])
                    params = inp.get("parameters") or {}
                    bsize = params.get("binary_data_size")
                    if bsize is not None:
                        bsize = int(bsize)
                        arr = np.frombuffer(bin_buf[offset : offset + bsize], dtype=dtype).reshape(shape)
                        offset += bsize
                    else:
                        arr = np.asarray(inp["data"], dtype=dtype).reshape(shape)
                    feeds[iname] = np.ascontiguousarray(arr)

                req_outs = [o["name"] for o in req.get("outputs", [])] or None
                results = pool.infer(feeds, req_outs)

                out_metas = []
                out_chunks = []
                for oname, oarr in results:
                    oarr_f32 = np.ascontiguousarray(oarr, dtype=np.float32)
                    obytes = oarr_f32.tobytes()
                    out_metas.append({
                        "name": oname,
                        "datatype": "FP32",
                        "shape": list(oarr_f32.shape),
                        "parameters": {"binary_data_size": len(obytes)},
                    })
                    out_chunks.append(obytes)

                resp_header = json.dumps(
                    {
                        "model_name": pool.name,
                        "model_version": pool.version,
                        "outputs": out_metas,
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                resp_body = resp_header + b"".join(out_chunks)

                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Inference-Header-Content-Length", str(len(resp_header)))
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)
            except Exception as exc:
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return KServeHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="Local KServe v2 GPU server for Macondo ONNX value nets.")
    ap.add_argument("--model-repo", default="artifacts/external/macondo-models")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (e.g. '0,1,2,3'; '-1' for CPU).")
    ap.add_argument(
        "--provider",
        choices=["auto", "cuda", "coreml", "cpu"],
        default="auto",
        help="ONNX Runtime execution provider (default: auto).",
    )
    ap.add_argument("--models", default="", help="Optional comma-separated subset of model names to load.")
    args = ap.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    only = [x.strip() for x in args.models.split(",") if x.strip()] or None
    models = load_model_repo(Path(args.model_repo), gpu_ids=gpu_ids, only_models=only, provider=args.provider)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(models))
    server.daemon_threads = True
    print(f"[triton-onnx] Listening on http://{args.host}:{args.port} ({list(models.keys())})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
