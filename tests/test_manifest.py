"""Tests for manifest-driven Zeroberry release loading (`zeroberry/manifest.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from zeroberry.manifest import load_release_defaults

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _make_dummy_release(tmp_path: Path) -> Path:
    rel = tmp_path / "v1.0" / "nwl23"
    rel.mkdir(parents=True)
    frozen = json.loads((REPO_ROOT / "runs/h100-r7-eval/frozen_champion_r7.json").read_text())
    files = [
        ("zeroberry-q-1.8m.pt", "proposal_q"),
        ("zeroberry-as-7.2m-a.pt", "afterstate_primary"),
        ("zeroberry-as-7.2m-b.pt", "afterstate_extra_1"),
        ("zeroberry-as-7.2m-c.pt", "afterstate_extra_2"),
        ("zeroberry-belief-3.8m.pt", "belief"),
        ("zeroberry-belief-observer-q-1.8m.pt", "belief_observer_q"),
    ]
    ckpts = []
    for fname, role in files:
        (rel / fname).write_bytes(b"stub")
        ckpts.append({"filename": fname, "role": role})
    skip = {
        "name",
        "frozen_at_utc",
        "frozen_git_sha",
        "preregistration",
        "sha256_prefix16",
        "agent",
        "as_checkpoint",
        "as_extra_checkpoints",
        "belief_checkpoint",
        "belief_observer_q",
        "belief_rerank_checkpoint",
        "belief_rerank_scale",
        "use_search",
    }
    sc = {k: v for k, v in frozen.items() if k not in skip}
    manifest = {
        "release": "v1.0",
        "lexicon": "NWL23",
        "checkpoints": ckpts,
        "tau_calibration": {"values": frozen["search_calibrated_tau"]},
        "search_config": sc,
    }
    (rel / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return rel


def test_eval_vs_macondo_weights_dir_matches_frozen_champion(tmp_path: Path) -> None:
    import eval_vs_macondo

    rel = _make_dummy_release(tmp_path)
    frozen = json.loads((REPO_ROOT / "runs/h100-r7-eval/frozen_champion_r7.json").read_text())

    args = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(rel),
        "--macondo-bot",
        "bestbot-infer",
    ])
    assert Path(args.agent) == rel / "zeroberry-q-1.8m.pt"
    assert Path(args.as_checkpoint) == rel / "zeroberry-as-7.2m-a.pt"
    assert [Path(p) for p in args.as_extra_checkpoints] == [
        rel / "zeroberry-as-7.2m-b.pt",
        rel / "zeroberry-as-7.2m-c.pt",
    ]
    assert Path(args.belief_checkpoint) == rel / "zeroberry-belief-3.8m.pt"
    assert Path(args.belief_observer_q) == rel / "zeroberry-belief-observer-q-1.8m.pt"
    assert args.search is True
    assert args.compile is True
    assert args.tta_transpose is True
    assert args.search_calibrated_tau == pytest.approx(frozen["search_calibrated_tau"])
    assert args.search_stage3_leaf_mode == "as_sym_de_ply2"
    assert args.search_late_peg_all_legal is True
    assert args.search_late_eg_soft_ms == 10.0
    assert args.search_late_eg_hard_ms == 30.0
    assert args.search_threads == 1
    assert args.eg_plies == 15
    assert args.eg_close_fw_margin == 20


def test_eval_vs_macondo_single_pass_preset_and_cli_overrides(tmp_path: Path) -> None:
    import eval_vs_macondo

    rel = _make_dummy_release(tmp_path)

    sp = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(rel),
        "--preset",
        "single-pass",
        "--macondo-bot",
        "macondo-tf",
    ])
    assert sp.search is False
    assert sp.endgame_solver is False
    assert sp.belief_checkpoint is None
    assert sp.tta_transpose is True
    assert len(sp.as_extra_checkpoints) == 2

    ov = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(rel),
        "--macondo-bot",
        "bestbot-infer",
        "--no-compile",
        "--no-belief",
        "--no-endgame-solver",
        "--search-r1",
        "64",
    ])
    assert ov.search is True
    assert ov.compile is False
    assert ov.belief_checkpoint is None
    assert ov.belief_observer_q is None
    assert ov.endgame_solver is False
    assert ov.search_r1 == 64


def test_eval_paired_weights_dir_and_override(tmp_path: Path) -> None:
    import eval_paired

    rel = _make_dummy_release(tmp_path)
    args = eval_paired.parse_args(["--weights-dir", str(rel), "--screen"])
    assert Path(args.agent) == rel / "zeroberry-q-1.8m.pt"
    assert Path(args.as_checkpoint) == rel / "zeroberry-as-7.2m-a.pt"
    assert args.as_top_k == 24
    assert args.rank_mode == "wp"
    assert args.hybrid_bag_threshold == 21
    assert args.tta_transpose is True
    assert args.compile is True

    ov = eval_paired.parse_args([
        "--weights-dir",
        str(rel),
        "--screen",
        "--no-tta-transpose",
        "--no-compile",
        "--as-top-k",
        "12",
    ])
    assert ov.tta_transpose is False
    assert ov.compile is False
    assert ov.as_top_k == 12


def test_cli_edge_cases_and_tau_file_validation(tmp_path: Path) -> None:
    import eval_vs_macondo

    rel = _make_dummy_release(tmp_path)

    # 1. --preset single-pass + --search should error
    with pytest.raises(SystemExit):
        eval_vs_macondo.parse_args([
            "--weights-dir",
            str(rel),
            "--preset",
            "single-pass",
            "--search",
            "--macondo-bot",
            "macondo-tf",
        ])

    # 2. --weights-dir + --no-search drops belief cleanly so idle nets aren't loaded
    ns = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(rel),
        "--no-search",
        "--macondo-bot",
        "macondo-tf",
    ])
    assert ns.search is False
    assert ns.belief_checkpoint is None
    assert ns.belief_observer_q is None

    # 3. --preset without --weights-dir should error
    with pytest.raises(SystemExit):
        eval_vs_macondo.parse_args([
            "--agent",
            "hasty",
            "--preset",
            "single-pass",
            "--macondo-bot",
            "macondo-tf",
        ])

    # 4. --help with bad --weights-dir exits 0 (prints help, does not raise FileNotFoundError)
    with pytest.raises(SystemExit) as excinfo:
        eval_vs_macondo.parse_args(["--weights-dir", str(tmp_path / "nope"), "--help"])
    assert excinfo.value.code == 0

    # 5. Missing tau_calibration.filename fails loudly instead of silently returning None
    mp = rel / "manifest.json"
    m = json.loads(mp.read_text())
    m["search_config"].pop("search_calibrated_tau", None)
    m["tau_calibration"] = {"filename": "missing_tau.json"}
    mp.write_text(json.dumps(m))
    with pytest.raises(FileNotFoundError):
        load_release_defaults(rel, preset="search")


def test_missing_manifest_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_release_defaults(tmp_path / "does_not_exist")
