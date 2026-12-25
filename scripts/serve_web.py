#!/usr/bin/env python3
"""Launch the Zeroberry web UI backed by local native PyTorch (MPS / CUDA / CPU) inference.

Usage:
    python scripts/serve_web.py
    python scripts/serve_web.py --weights-dir artifacts/weights/v1.1/nwl23 --port 8765
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import time
import webbrowser

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Serve the Zeroberry web UI with native local Python (MPS / CUDA / CPU) inference."
    )
    p.add_argument(
        "--weights-dir",
        default=str(ROOT_DIR / "artifacts" / "weights" / "v1.5" / "nwl23"),
        help="Path to downloaded Zeroberry release weights dir or manifest.json (default: v1.5).",
    )
    p.add_argument(
        "--device",
        default="auto",
        help="Torch device: auto (cuda -> mps -> cpu), mps, cuda, cuda:0, cpu.",
    )
    p.add_argument("--lexicon", default="NWL23", help="MAGPIE lexicon name (default: NWL23).")
    p.add_argument(
        "--threads",
        type=int,
        default=0,
        help="C thread-pool workers for MAGPIE movegen/endgame (default: 0 = auto).",
    )
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p.add_argument(
        "--dist-dir",
        default=str(ROOT_DIR / "web" / "app" / "dist"),
        help="Path to built web frontend dist/ directory.",
    )
    p.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser tab on startup.",
    )
    args = p.parse_args(argv)

    try:
        import uvicorn
    except ImportError as exc:
        print(
            "Missing web server dependencies. Install them with:\n"
            "  pip install -e '.[web]'   # or: uv pip install 'fastapi>=0.115' 'uvicorn[standard]>=0.32'",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    dist_dir = Path(args.dist_dir)
    if not (dist_dir / "index.html").is_file():
        print(
            f"Built frontend not found at {dist_dir / 'index.html'}.\n"
            "Build it once with:\n"
            "  cd web/app && npm ci && npm run build",
            file=sys.stderr,
        )
        return 1

    from zeroberry.web_server import LocalZeroberryEngine, create_app

    t0 = time.perf_counter()
    print(f"Loading Zeroberry weights from {args.weights_dir} (device={args.device})...")
    engine = LocalZeroberryEngine(
        weights_dir=args.weights_dir,
        device=args.device,
        lexicon=args.lexicon,
        num_threads=args.threads,
    )
    dev_label = f"{engine.device} + ANE" if engine.ane_active else engine.device
    print(
        f"Loaded Zeroberry {engine.version} on {dev_label} ({engine.backend}, {engine.num_threads} threads) "
        f"in {time.perf_counter() - t0:.2f}s."
    )

    app = create_app(engine, dist_dir=dist_dir)
    url = f"http://{args.host}:{args.port}/"
    print(f"Serving Zeroberry Local UI at {url} (Ctrl+C to stop)")

    if not args.no_browser:
        def _open() -> None:
            time.sleep(0.8)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
