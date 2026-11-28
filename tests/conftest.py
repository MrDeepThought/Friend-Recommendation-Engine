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


@pytest.fixture(scope="session")
def serving(tmp_path_factory):
    """A trained run of every kind of model with its serving bundles (spec 08)."""
    import serving as helpers

    return helpers.build(tmp_path_factory.mktemp("serving"))
