"""Shared pytest fixtures for zeroberry tests."""

from __future__ import annotations

import pytest

from zeroberry import GameContext


@pytest.fixture(scope="session")
def ctx():
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as context:
        yield context


@pytest.fixture(scope="session")
def ctx_no_wmp():
    with GameContext(lexicon="NWL23", use_wmp=False, use_rit=False) as context:
        yield context
