"""Shared test fixtures."""

# fblp is imported before anything imports torch, so that the MPS fallback takes effect.
import fblp  # noqa: F401  # isort: skip

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root() -> Path:
    """The repository root."""
    return REPO_ROOT
