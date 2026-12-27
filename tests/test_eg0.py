"""Unit tests for strictly zero-prior Open-Hands `bag == 0` Evaluator (`ZeroBerryEG0Net`)."""

from __future__ import annotations

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES
from zeroberry.manifest import load_release_defaults
from zeroberry.models.eg0 import (
    DELTA_MAX,
    DELTA_MIN,
    NUM_DELTA_BINS,
    EG0ModelConfig,
    ZeroBerryEG0Net,
    delta_logits_to_expected_delta,
    delta_logits_to_mover_wp,
    delta_to_bin,
    transpose_eg0_board_tensors,
)


def _dummy_batch(n: int = 4, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "board_tiles": torch.randint(0, ALPHABET_SIZE, (n, BOARD_SQUARES), generator=g, dtype=torch.uint8),
        "board_is_blank": torch.randint(0, 2, (n, BOARD_SQUARES), generator=g, dtype=torch.uint8),
        "cross_sets": torch.randint(0, 1 << 27, (n, BOARD_SQUARES, 2), generator=g, dtype=torch.int32),
        "cross_scores": torch.randint(0, 40, (n, BOARD_SQUARES, 2), generator=g, dtype=torch.int16),
        "anchors": torch.randint(0, 2, (n, BOARD_SQUARES, 2), generator=g, dtype=torch.uint8),
        "mover_rack": torch.randint(0, 2, (n, ALPHABET_SIZE), generator=g, dtype=torch.uint8),
        "opp_rack": torch.randint(0, 2, (n, ALPHABET_SIZE), generator=g, dtype=torch.uint8),
        "consec": torch.randint(0, 4, (n,), generator=g, dtype=torch.int16),
        "turn": torch.randint(15, 28, (n,), generator=g, dtype=torch.int16),
    }


def test_delta_mode_strictly_score_invariant() -> None:
    """In mode='delta', logits must be bit-identical regardless of score inputs."""
    net = ZeroBerryEG0Net(EG0ModelConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128, d_head_hidden=64, mode="delta"))
    net.eval()
    b = _dummy_batch(3, seed=7)
    with torch.inference_mode():
        out1 = net(**b, my_score=torch.tensor([350, 400, 200]), opp_score=torch.tensor([350, 300, 450]))
        out2 = net(**b, my_score=torch.tensor([100, 900, 500]), opp_score=torch.tensor([900, 100, 100]))
    assert out1.shape == (3, NUM_DELTA_BINS)
    assert torch.equal(out1, out2)


def test_delta_wp_exact_sign_convention() -> None:
    """Verify exact WP = P(cur_lead_mover + Δ > 0) + 0.5 * P(cur_lead_mover + Δ == 0) & root inversion."""
    logits = torch.full((3, NUM_DELTA_BINS), -1e9)
    # Row 0: deterministic Δ = +20; Row 1: deterministic Δ = -15; Row 2: 50/50 Δ ∈ {+10, +30}
    logits[0, delta_to_bin(torch.tensor(20))] = 0.0
    logits[1, delta_to_bin(torch.tensor(-15))] = 0.0
    logits[2, delta_to_bin(torch.tensor(10))] = 0.0
    logits[2, delta_to_bin(torch.tensor(30))] = 0.0

    # Mover leads: -20 (tie!), +15 (tie!), -20 (50% win, 50% loss -> 0.5)
    wp_m = delta_logits_to_mover_wp(logits, torch.tensor([-20, 15, -20]))
    assert torch.allclose(wp_m, torch.tensor([0.5, 0.5, 0.5]), atol=1e-6)

    # Strict win / strict loss checks
    wp_w = delta_logits_to_mover_wp(logits, torch.tensor([-19, 16, -9]))
    assert torch.allclose(wp_w, torch.tensor([1.0, 1.0, 1.0]), atol=1e-6)
    wp_l = delta_logits_to_mover_wp(logits, torch.tensor([-21, 14, -31]))
    assert torch.allclose(wp_l, torch.tensor([0.0, 0.0, 0.0]), atol=1e-6)

    # Root mover checks: after_lead_us = +20 => opp cur_lead = -20
    # Row 0 (Δ_opp = +20): tie => WP_us = 0.5
    # Row 2 (50% Δ_opp=+10, 50% Δ_opp=+30): at after_lead_us=+20, 50% win (+10 < +20), 50% loss (+30 > +20) => WP_us = 0.5
    # At after_lead_us = +10: Row 2 has 50% tie (Δ_opp=+10) + 50% loss (Δ_opp=+30) => WP_us = 0.25!
    wp_us = 1.0 - delta_logits_to_mover_wp(logits[2:3], torch.tensor([-10]))
    assert torch.allclose(wp_us, torch.tensor([0.25]), atol=1e-6)

    # Expected delta check
    ed = delta_logits_to_expected_delta(logits)
    assert torch.allclose(ed, torch.tensor([20.0, -15.0, 20.0]), atol=1e-4)

    # Clamping bounds check
    assert int(delta_to_bin(torch.tensor(DELTA_MIN - 50))) == 0
    assert int(delta_to_bin(torch.tensor(DELTA_MAX + 50))) == NUM_DELTA_BINS - 1


def test_transpose_helper_is_involution() -> None:
    """Applying board transpose twice restores exact original tensors."""
    b = _dummy_batch(2, seed=42)
    t1 = transpose_eg0_board_tensors(b["board_tiles"], b["board_is_blank"], b["cross_sets"], b["cross_scores"], b["anchors"])
    t2 = transpose_eg0_board_tensors(*t1)
    for k, orig, back in zip(
        ("board_tiles", "board_is_blank", "cross_sets", "cross_scores", "anchors"),
        (b["board_tiles"], b["board_is_blank"], b["cross_sets"], b["cross_scores"], b["anchors"]),
        t2,
    ):
        assert torch.equal(orig, back), f"Mismatch on {k}"


def test_warmstart_from_v15_as4() -> None:
    """Verify clean warm-start from v1.5 AS-4L160 checkpoint."""
    rel = load_release_defaults("artifacts/weights/v1.5/nwl23", preset="search")
    net = ZeroBerryEG0Net(EG0ModelConfig(d_model=160, n_heads=4, n_layers=4, d_ff=480, d_head_hidden=256, mode="delta"))
    loaded = net.load_warmstart_from_as(rel["rollout_as_checkpoint"])
    assert "playable_cs_proj.weight" in loaded
    assert "blocks.0.qkv.weight" in loaded
    assert "blocks.3.fc2.weight" in loaded
    assert "trunk_ln.weight" in loaded
    assert len(loaded) >= 40
    # Forward pass works cleanly
    b = _dummy_batch(2, seed=3)
    with torch.inference_mode():
        out = net(**b)
    assert out.shape == (2, NUM_DELTA_BINS)
    assert torch.isfinite(out).all()
