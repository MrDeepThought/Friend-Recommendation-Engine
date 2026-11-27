"""Torch device selection."""

import os
import warnings

import torch

import fblp


def get_device(pref: str = "auto") -> torch.device:
    """Return the torch device to use.

    Args:
        pref: ``"auto"`` (CUDA, then MPS, then CPU), ``"cpu"``, ``"mps"``, ``"cuda"`` or
            ``"cuda:<index>"``. Set ``device=cpu`` in the config to avoid operators that
            MPS doesn't support.

    Returns:
        The selected device.

    Raises:
        ValueError: If ``pref`` isn't one of the values above.
        RuntimeError: If the requested accelerator isn't available.
    """
    pref = pref.strip().lower()
    if pref == "auto":
        if torch.cuda.is_available():
            pref = "cuda"
        elif torch.backends.mps.is_available():
            pref = "mps"
        else:
            pref = "cpu"

    kind = pref.split(":", 1)[0]
    if kind not in {"cpu", "mps", "cuda"}:
        raise ValueError(f"Unknown device {pref!r}; use auto, cpu, mps or cuda[:index]")
    if kind == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but isn't available")
    if kind == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but isn't available")
        _enable_mps_fallback()
    return torch.device(pref)


def _enable_mps_fallback() -> None:
    """Ask for CPU fallback on unsupported MPS operators, and warn if it's too late."""
    os.environ.setdefault(fblp.MPS_FALLBACK_VAR, "1")
    if fblp.MPS_FALLBACK_TOO_LATE:
        warnings.warn(
            f"torch was imported before fblp, so {fblp.MPS_FALLBACK_VAR} has no effect in "
            "this process. Import fblp first, set the variable in your shell, or use "
            "device=cpu.",
            RuntimeWarning,
            stacklevel=3,
        )
