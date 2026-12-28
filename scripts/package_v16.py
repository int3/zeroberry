#!/usr/bin/env python3
"""Freeze and package Zeroberry v1.6 (`R24-Full`) into `artifacts/weights/v1.6/nwl23/`.

Copies/hardlinks the unchanged v1.5 weights + `zeroberry-eg0-4l160-1.3m.pt` (from
`artifacts/checkpoints/r21_eg0_4l160_480k.pt`), writes a self-contained `manifest.json`
with verified SHA256 hashes and exact `R24-Full` search defaults, and mirrors the
manifest JSON to `runs/r24-strength-integration/manifest_v16.json` for git durability.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import torch

ROOT = Path(__file__).resolve().parent.parent
V15_DIR = ROOT / "artifacts/weights/v1.5/nwl23"
V16_DIR = ROOT / "artifacts/weights/v1.6/nwl23"
EG0_SRC = ROOT / "artifacts/checkpoints/r21_eg0_4l160_480k.pt"
EG0_DST_NAME = "zeroberry-eg0-4l160-1.3m.pt"
COMMITTED_MANIFEST = ROOT / "runs/r24-strength-integration/manifest_v16.json"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    assert V15_DIR.is_dir(), f"Missing v1.5 weights dir: {V15_DIR}"
    assert EG0_SRC.is_file(), f"Missing EG0 checkpoint: {EG0_SRC}"

    V16_DIR.mkdir(parents=True, exist_ok=True)
    m15 = json.loads((V15_DIR / "manifest.json").read_text(encoding="utf-8"))

    # Copy all v1.5 checkpoints + tau-calibration.json
    for fname in [c["filename"] for c in m15["checkpoints"]] + [m15["tau_calibration"]["filename"]]:
        src = V15_DIR / fname
        dst = V16_DIR / fname
        if dst.exists():
            dst.unlink()
        shutil.copy2(src, dst)

    # Copy EG0 checkpoint
    eg0_dst = V16_DIR / EG0_DST_NAME
    if eg0_dst.exists():
        eg0_dst.unlink()
    shutil.copy2(EG0_SRC, eg0_dst)

    ck = torch.load(eg0_dst, map_location="cpu", weights_only=False)
    eg0_params = int(sum(int(v.numel()) for v in ck["model_state_dict"].values()))
    eg0_size = int(eg0_dst.stat().st_size)
    eg0_sha = _sha256(eg0_dst)

    git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()

    m16 = copy.deepcopy(m15)
    m16["release"] = "v1.6"
    m16["internal_champion_name"] = "R24-Full-v1.6"
    m16["frozen_git_sha"] = git_sha
    m16["checkpoints"].append({
        "filename": EG0_DST_NAME,
        "role": "eg0_inner",
        "params": eg0_params,
        "size_bytes": eg0_size,
        "sha256": eg0_sha,
        "internal_lineage": "r21_eg0_4l160_480k.pt",
        "description": "Open-hands score-invariant ZeroBerryEG0Net (4L d=160, mode=delta, 480k deployment-matched training) for batched bag 3..7 inner bag 1/2 blood_eg0 hybrid",
    })

    sc = m16["search_config"]
    sc.update({
        "eg_backend": "blood_late",
        "blood_late_s1_budget": 250,
        "blood_late_budget": 1000,
        "blood_late_line_cache": True,
        "search_r1": 512,
        "search_r2": 768,
        "search_r3": 768,
        "search_eoc_stop_eps": 0.0001,
        "inner_eg0_mode": "blood_eg0",
        "inner_eg0_proposer": "q_as4",
        "inner_eg0_k": 12,
        "inner_eg0_c_budget": 16,
        "inner_eg0_s23_only": True,
        "inner_eg0_max_bag": 7,
        "search_bag2_honest_1tile": True,
        "search_bag2_honest_opp_k": 8,
        "search_bag2_honest_opp_budget": 2000,
    })

    m16["v16_validation_summary"] = {
        "upgrade_summary": (
            "Zeroberry v1.6 (R24-Full): MIT Blood endgame backend (`eg_backend=blood_late`, 250/1000 + SWAR line cache) "
            "+ midgame M2_2x (512/768/768, eoc=1e-4) + batched bag 3..7 `blood_eg0` hybrid (`eg4_480k_deploy`, `q_as4 k=12`, "
            "`c_budget=16`, `s23_only=True`, `max_bag=7`) + honest bag==2 1-tile opponent info-set recheck (`bag2_honest_1tile=True`). "
            "All neural weights except newly added 5.4 MB `ZeroBerryEG0Net` are bit-identical to v1.5."
        ),
        "test_vs_bestbot_infer_status": "skipped_by_user_decision (full-game claim is non-inferior to v1.5 with verified component-level gains; do not compare directly against v1.5 TEST rows)",
        "val_h2h_r24_full_vs_v15_512p": {
            "split": "val (VAL_SEED=100000, pair_offset=400000, peg_prefix=0)",
            "pairs": 512,
            "games": 1024,
            "wr": 0.5063,
            "wr_ci95": 0.0216,
            "z": 0.58,
            "spread": 0.78,
            "spread_ci95": 3.55,
            "bag0_mean_lead": 2.85,
            "v16_warm_sec_pg": 20.35,
            "v15_warm_sec_pg": 17.85,
            "v16_p95_ms": 5930.5,
            "v15_p95_ms": 8842.9,
            "p95_speedup": 1.49,
        },
        "component_proofs": {
            "r23_blood_late_250_1000_val_256p": {"wr": 0.5000, "ci95": 0.0112, "full_game_speedup": 1.44, "delta_sec_pg": -5.63},
            "r24_midgame_m2_2x_1135_turns": {"bps_pg": 11.31, "ci95": 9.42, "z": 2.35},
            "r24_bag3_7_batched_blood_eg0_471_roots": {"exploratory_pooled_bps_pg": 12.72, "ci95": 8.82, "confirm_all_bag_bps_pg": 5.40, "confirm_ci95": 16.46},
            "r20_bag2_honest_1tile_100_roots": {"bps_pg": 7.4, "ci95": 6.7},
            "r25_midgame_search_audit_5613_roots": "No detectable gain (>=30 bps/pg at 80% power) above M2_2x from M3_4x, smooth 4-ply, or bundled +14s search.",
        },
        "live_alleten_ply22_production_canary": {
            "top1": "ex.EELLNT (#1 GTO)",
            "latency_sec_q_as4": 11.51,
            "latency_sec_q8": 8.14,
            "v15_baseline_top1": "B6.ALLEE (3.69s)",
        },
    }

    # Verify all checkpoint sha256s in v16_dir
    for c in m16["checkpoints"]:
        p = V16_DIR / c["filename"]
        actual = _sha256(p)
        assert actual == c["sha256"], f"SHA256 mismatch on {p}: {actual} != {c['sha256']}"

    out_text = json.dumps(m16, indent=2) + "\n"
    (V16_DIR / "manifest.json").write_text(out_text, encoding="utf-8")
    COMMITTED_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    COMMITTED_MANIFEST.write_text(out_text, encoding="utf-8")
    total_mb = sum((V16_DIR / c["filename"]).stat().st_size for c in m16["checkpoints"]) / (1024 * 1024)
    print(f"Packaged Zeroberry v1.6 -> {V16_DIR} ({len(m16['checkpoints'])} checkpoints, {total_mb:.2f} MB)")
    print(f"Committed manifest mirror -> {COMMITTED_MANIFEST}")


if __name__ == "__main__":
    main()
