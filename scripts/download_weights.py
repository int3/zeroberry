#!/usr/bin/env python3
"""Download and verify pre-trained Zeroberry model weights from Hugging Face (int3/zeroberry)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    default_out = Path(__file__).resolve().parent.parent / "artifacts" / "weights"
    p = argparse.ArgumentParser(description="Download Zeroberry weights from Hugging Face.")
    p.add_argument("--repo-id", default="int3/zeroberry", help="Hugging Face repo ID.")
    p.add_argument("--revision", default="v1.5", help="Git tag/branch revision (default: v1.5).")
    p.add_argument(
        "--version",
        default=None,
        help="Release directory inside repo (defaults to --revision).",
    )
    p.add_argument("--lexicon", default="nwl23", help="Lexicon subdirectory (default: nwl23).")
    p.add_argument(
        "--out-dir",
        default=str(default_out),
        help="Local destination directory (default: <repo>/artifacts/weights).",
    )
    p.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip SHA256 verification against manifest.json.",
    )
    args = p.parse_args(argv)

    from huggingface_hub import snapshot_download

    version = args.version or args.revision
    allow_pattern = f"{version}/{args.lexicon}/*"
    out_path = Path(args.out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    local_dir = snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,
        local_dir=str(out_path),
        allow_patterns=[allow_pattern],
    )
    target = Path(local_dir) / version / args.lexicon
    if not target.is_dir():
        print(
            f"Error: no files matched '{allow_pattern}' in {args.repo_id}@{args.revision}.",
            file=sys.stderr,
        )
        return 1

    print(f"Downloaded {args.repo_id}@{args.revision} ({allow_pattern}) -> {target}")
    for f in sorted(target.iterdir()):
        if f.is_file():
            print(f"  {f.name:40s} ({f.stat().st_size / 1e6:5.2f} MB)")

    manifest_path = target / "manifest.json"
    if not args.skip_verify and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks = [(c["filename"], c["sha256"]) for c in manifest.get("checkpoints", [])]
        tau = manifest.get("tau_calibration")
        if tau and "filename" in tau and "sha256" in tau:
            checks.append((tau["filename"], tau["sha256"]))
        for fname, want in checks:
            fpath = target / fname
            if not fpath.is_file():
                print(f"Error: expected file missing from download: {fpath}", file=sys.stderr)
                return 1
            got = _sha256(fpath)
            if got != want:
                print(
                    f"Error: SHA256 mismatch for {fname}: got {got[:16]}, expected {want[:16]}",
                    file=sys.stderr,
                )
                return 1
        print(f"Verified SHA256 checksums for all {len(checks)} files against manifest.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
