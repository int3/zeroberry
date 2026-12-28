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


def _make_dummy_v11_release(tmp_path: Path) -> Path:
    rel = tmp_path / "v1.1" / "nwl23"
    rel.mkdir(parents=True)
    frozen = json.loads((REPO_ROOT / "runs/h100-r7-eval/frozen_champion_r7.json").read_text())
    files = [
        ("zeroberry-q-1.8m.pt", "proposal_q"),
        ("zeroberry-as-7.2m-a.pt", "afterstate_primary"),
        ("zeroberry-as-7.2m-b.pt", "afterstate_extra_1"),
        ("zeroberry-as-7.2m-c.pt", "afterstate_extra_2"),
        ("zeroberry-belief-3.8m.pt", "belief"),
        ("zeroberry-belief-observer-q-1.8m.pt", "belief_observer_q"),
        ("zeroberry-cached-vleaf-0.9m.pt", "cached_vleaf"),
        ("zeroberry-as-4l160-1.3m.pt", "rollout_as"),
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
    sc.update({
        "search_r1": 256,
        "search_r2": 384,
        "search_stage1_leaf_mode": "cached_vleaf",
        "search_leaf_fast_single": True,
        "search_rollout_as_min_bag": 3,
        "search_opp_as_k": 4,
        "search_hybrid_bag": 0,
        "search_adaptive_halve_z": 2.0,
        "search_late_eg_max_bag": 14,
    })
    manifest = {
        "release": "v1.1",
        "lexicon": "NWL23",
        "checkpoints": ckpts,
        "tau_calibration": {"values": frozen["search_calibrated_tau"]},
        "search_config": sc,
    }
    (rel / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return rel


def test_v11_manifest_loads_cached_vleaf_and_rollout_as(tmp_path: Path) -> None:
    import eval_vs_macondo

    rel = _make_dummy_v11_release(tmp_path)
    args = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(rel),
        "--macondo-bot",
        "bestbot-infer",
    ])
    assert Path(args.cached_vleaf_checkpoint) == rel / "zeroberry-cached-vleaf-0.9m.pt"
    assert Path(args.cached_vleaf_base_as_checkpoint) == rel / "zeroberry-as-7.2m-a.pt"
    assert Path(args.rollout_as_checkpoint) == rel / "zeroberry-as-4l160-1.3m.pt"
    assert args.search_stage1_leaf_mode == "cached_vleaf"
    assert args.search_r1 == 256
    assert args.search_r2 == 384
    assert args.search_opp_as_k == 4
    assert args.search_adaptive_halve_z == 2.0
    assert args.search_leaf_fast_single is True
    assert args.search_rollout_as_min_bag == 3
    assert args.search_hybrid_bag == 0

    # Single-pass preset and --no-search must clear search-only auxiliary checkpoints
    sp = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(rel),
        "--preset",
        "single-pass",
        "--macondo-bot",
        "macondo-tf",
    ])
    assert sp.cached_vleaf_checkpoint is None
    assert sp.cached_vleaf_base_as_checkpoint is None
    assert sp.rollout_as_checkpoint is None

    ns = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(rel),
        "--no-search",
        "--macondo-bot",
        "macondo-tf",
    ])
    assert ns.cached_vleaf_checkpoint is None
    assert ns.cached_vleaf_base_as_checkpoint is None
    assert ns.rollout_as_checkpoint is None

    # Overriding --cached-vleaf-checkpoint without --cached-vleaf-base-as-checkpoint clears manifest base
    ov = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(rel),
        "--cached-vleaf-checkpoint",
        "/tmp/custom_vleaf_4l.pt",
        "--macondo-bot",
        "bestbot-infer",
    ])
    assert ov.cached_vleaf_checkpoint == "/tmp/custom_vleaf_4l.pt"
    assert ov.cached_vleaf_base_as_checkpoint is None

    # Explicit --cached-vleaf-base-as-checkpoint is preserved even when --cached-vleaf-checkpoint is overridden
    ov_explicit = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(rel),
        "--cached-vleaf-checkpoint",
        "/tmp/custom_vleaf_4l.pt",
        "--cached-vleaf-base-as-checkpoint",
        "/tmp/custom_base_4l.pt",
        "--macondo-bot",
        "bestbot-infer",
    ])
    assert ov_explicit.cached_vleaf_base_as_checkpoint == "/tmp/custom_base_4l.pt"


def test_real_v11_manifest_matches_r8_test_eval_cli_args() -> None:
    """When local `artifacts/weights/v1.1/nwl23/manifest.json` is staged, assert full
    search/belief parity with `runs/r8-test-z4a-vs-bestbot-infer/eval.json`."""
    import eval_vs_macondo

    real_rel = REPO_ROOT / "artifacts/weights/v1.1/nwl23"
    if not (real_rel / "manifest.json").is_file():
        pytest.skip("v1.1 weights not staged locally")

    r8_cli = json.loads(
        (REPO_ROOT / "runs/r8-test-z4a-vs-bestbot-infer/eval.json").read_text()
    )["cli_args"]
    args = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(real_rel),
        "--macondo-bot",
        "bestbot-infer",
    ])
    skip_keys = {
        # Paths & runtime/harness flags intentionally different from manifest defaults
        "weights_dir",
        "preset",
        "agent",
        "as_checkpoint",
        "as_extra_checkpoints",
        "belief_checkpoint",
        "belief_observer_q",
        "cached_vleaf_checkpoint",
        "cached_vleaf_base_as_checkpoint",
        "rollout_as_checkpoint",
        "search_threads",
        "compile",
        "split",
        "pairs",
        "pair_offset",
        "workers",
        "gpus",
        "device",
        "amp_dtype",
        "macondo_threads",
        "out",
    }
    for k, want in r8_cli.items():
        if k in skip_keys or not hasattr(args, k):
            continue
        got = getattr(args, k)
        assert got == want, f"v1.1 manifest mismatch on {k}: got {got!r}, expected {want!r}"


def test_real_v12_manifest_loads_coarse_q_eoc_and_movegen_budgets() -> None:
    """When local `artifacts/weights/v1.2/nwl23/manifest.json` is staged, assert v1.2
    loads CoarseQHead, EOC, B1 rollout-K, and deterministic MovegenBudget defaults."""
    import eval_vs_macondo

    real_rel = REPO_ROOT / "artifacts/weights/v1.2/nwl23"
    if not (real_rel / "manifest.json").is_file():
        pytest.skip("v1.2 weights not staged locally")

    args = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(real_rel),
        "--macondo-bot",
        "bestbot-infer",
    ])
    assert args.coarse_q_checkpoint == str(real_rel / "zeroberry-coarse-q-13k.pt")
    assert args.coarse_q_k == 64
    assert args.search_eoc_stop_eps == pytest.approx(0.0002)
    assert args.search_eoc_chunk_worlds == 96
    assert args.search_opp_as_k == 2
    assert args.search_late_rollout_as_k == 4
    assert args.eg_movegen_budget == 256000
    assert args.search_late_eg_movegen_budget == 8000
    assert args.search_bag1_eg_movegen_budget == 32000
    assert args.search_bag2_eg_movegen_budget == 32000
    assert args.search_bag12_bnb is True


def test_v16_manifest_loads_blood_late_m2_and_eg0_inner(tmp_path: Path) -> None:
    """Verify v1.6 (`R24-Full`) manifest wires eg0_inner, blood_late, M2_2x, and bag2_honest_1tile."""
    import eval_vs_macondo

    committed = REPO_ROOT / "runs/r24-strength-integration/manifest_v16.json"
    assert committed.is_file(), f"Missing committed v1.6 manifest mirror: {committed}"
    m16 = json.loads(committed.read_text(encoding="utf-8"))
    rel = tmp_path / "v1.6" / "nwl23"
    rel.mkdir(parents=True)
    for c in m16["checkpoints"]:
        (rel / c["filename"]).write_bytes(b"stub")
    (rel / m16["tau_calibration"]["filename"]).write_text("{}", encoding="utf-8")
    (rel / "manifest.json").write_text(json.dumps(m16, indent=2), encoding="utf-8")

    args = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(rel),
        "--macondo-bot",
        "bestbot-infer",
    ])
    assert args.eg_backend == "blood_late"
    assert args.blood_late_s1_budget == 250
    assert args.blood_late_budget == 1000
    assert args.blood_late_line_cache is True
    assert args.search_r1 == 512
    assert args.search_r2 == 768
    assert args.search_r3 == 768
    assert args.search_eoc_stop_eps == pytest.approx(0.0001)
    assert Path(args.inner_eg0_checkpoint) == rel / "zeroberry-eg0-4l160-1.3m.pt"
    assert args.inner_eg0_mode == "blood_eg0"
    assert args.inner_eg0_proposer == "q_as4"
    assert args.inner_eg0_k == 12
    assert args.inner_eg0_c_budget == 16
    assert args.inner_eg0_s23_only is True
    assert args.inner_eg0_max_bag == 7
    assert args.search_bag2_honest_1tile is True
    assert args.search_bag2_honest_opp_k == 8
    assert args.search_bag2_honest_opp_budget == 2000

    sp = eval_vs_macondo.parse_args([
        "--weights-dir",
        str(rel),
        "--preset",
        "single-pass",
        "--macondo-bot",
        "macondo-tf",
    ])
    assert sp.inner_eg0_checkpoint is None
    assert sp.blood_peg_eg0_checkpoint is None
