"""Manifest loader for self-contained Zeroberry weight releases (`manifest.json`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def resolve_manifest_path(weights_dir_or_manifest: str | Path) -> tuple[Path, Path]:
    """Return `(base_dir, manifest_path)` from either a weights directory or manifest JSON."""
    p = Path(weights_dir_or_manifest)
    if p.is_dir():
        manifest_path = p / "manifest.json"
        base_dir = p
    else:
        manifest_path = p
        base_dir = p.parent
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Zeroberry manifest not found at {manifest_path}. "
            "Run `scripts/download_weights.py` or pass a valid --weights-dir."
        )
    return base_dir, manifest_path


def load_release_defaults(
    weights_dir_or_manifest: str | Path,
    *,
    preset: str = "search",
    for_paired_eval: bool = False,
) -> dict[str, Any]:
    """Build argparse defaults from a release `manifest.json`.

    Parameters
    ----------
    weights_dir_or_manifest:
        Path to a downloaded weights directory (e.g. `artifacts/weights/v1.1/nwl23`)
        or directly to its `manifest.json`.
    preset:
        - `"search"`: full search + belief + exact endgame solver (default for `eval_vs_macondo.py`).
        - `"single-pass"`: `Q + AS` ensemble + TTA with search, belief, and endgame solver disabled.
    for_paired_eval:
        When True, return only keys accepted by `scripts/eval_paired.py` (single primary AS + Q + TTA).
    """
    if preset not in ("search", "single-pass"):
        raise ValueError(f"Unsupported preset {preset!r}; expected 'search' or 'single-pass'")

    base_dir, manifest_path = resolve_manifest_path(weights_dir_or_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    by_role: dict[str, Path] = {}
    extra_as: list[tuple[str, Path]] = []
    for entry in manifest.get("checkpoints", []):
        role = str(entry["role"])
        fpath = base_dir / str(entry["filename"])
        if not fpath.is_file():
            raise FileNotFoundError(
                f"Checkpoint for role {role!r} missing: {fpath} (referenced by {manifest_path})"
            )
        if role.startswith("afterstate_extra"):
            extra_as.append((role, fpath))
        else:
            by_role[role] = fpath
    extra_as.sort(key=lambda kv: kv[0])

    if "proposal_q" not in by_role:
        raise ValueError(f"Manifest {manifest_path} missing required checkpoint role 'proposal_q'")

    sc = dict(manifest.get("search_config") or {})
    tau_vals = sc.get("search_calibrated_tau")
    if tau_vals is None:
        tau_cfg = manifest.get("tau_calibration") or {}
        if "values" in tau_cfg:
            tau_vals = list(tau_cfg["values"])
        elif "filename" in tau_cfg:
            tau_file = base_dir / str(tau_cfg["filename"])
            if not tau_file.is_file():
                raise FileNotFoundError(
                    f"Tau calibration file missing: {tau_file} (referenced by {manifest_path})"
                )
            tau_data = json.loads(tau_file.read_text(encoding="utf-8"))
            b = tau_data.get("buckets", {})
            req_buckets = ("bag>=35", "bag_15_34", "bag_8_14", "bag_3_7")
            missing_b = [k for k in req_buckets if k not in b or "tau" not in b[k]]
            if missing_b:
                raise ValueError(
                    f"Tau calibration file {tau_file} missing required buckets: {missing_b}"
                )
            tau_vals = [float(b[k]["tau"]) for k in req_buckets]

    if for_paired_eval:
        out: dict[str, Any] = {
            "agent": str(by_role["proposal_q"]),
            "as_checkpoint": str(by_role["afterstate_primary"])
            if "afterstate_primary" in by_role
            else None,
            "as_top_k": int(sc.get("as_top_k", 24)),
            "rank_mode": str(sc.get("rank_mode", "wp")),
            "hybrid_bag_threshold": int(sc.get("hybrid_bag_threshold", 21)),
            "tta_transpose": bool(sc.get("tta_transpose", True)),
            "compile": bool(sc.get("compile", True)),
        }
        return out

    defaults: dict[str, Any] = {
        "agent": str(by_role["proposal_q"]),
        "as_checkpoint": str(by_role["afterstate_primary"])
        if "afterstate_primary" in by_role
        else None,
        "as_extra_checkpoints": [str(p) for _, p in extra_as],
        "as_top_k": int(sc.get("as_top_k", 24)),
        "rank_mode": str(sc.get("rank_mode", "wp")),
        "hybrid_bag_threshold": int(sc.get("hybrid_bag_threshold", 21)),
        "tta_transpose": bool(sc.get("tta_transpose", True)),
        "compile": bool(sc.get("compile", True)),
    }

    if preset == "single-pass":
        defaults.update({
            "search": False,
            "endgame_solver": False,
            "belief_checkpoint": None,
            "belief_observer_q": None,
            "cached_vleaf_checkpoint": None,
            "cached_vleaf_base_as_checkpoint": None,
            "rollout_as_checkpoint": None,
            "coarse_q_checkpoint": None,
            "inner_eg0_checkpoint": None,
            "blood_peg_eg0_checkpoint": None,
        })
        return defaults

    # Full search + belief preset
    defaults.update(sc)
    defaults["search"] = True
    defaults["use_search"] = True
    if tau_vals is not None:
        defaults["search_calibrated_tau"] = [float(x) for x in tau_vals]
    if "belief" in by_role:
        defaults["belief_checkpoint"] = str(by_role["belief"])
    if "belief_observer_q" in by_role:
        defaults["belief_observer_q"] = str(by_role["belief_observer_q"])
    if "cached_vleaf" in by_role:
        defaults["cached_vleaf_checkpoint"] = str(by_role["cached_vleaf"])
        if "afterstate_primary" in by_role:
            defaults["cached_vleaf_base_as_checkpoint"] = str(by_role["afterstate_primary"])
    if "rollout_as" in by_role:
        defaults["rollout_as_checkpoint"] = str(by_role["rollout_as"])
    if "coarse_q" in by_role:
        defaults["coarse_q_checkpoint"] = str(by_role["coarse_q"])
    if "eg0_inner" in by_role:
        defaults["inner_eg0_checkpoint"] = str(by_role["eg0_inner"])
    if "blood_peg_eg0" in by_role:
        defaults["blood_peg_eg0_checkpoint"] = str(by_role["blood_peg_eg0"])
    return defaults
