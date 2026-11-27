"""Environment report: library versions, accelerators and optional PyG extensions."""

import importlib
import platform
from importlib import metadata

import torch

PYG_EXTENSIONS = ("pyg_lib", "torch_sparse", "torch_cluster")


def import_error(module: str) -> str | None:
    """Try to import ``module``. Return ``None`` on success, otherwise the error text.

    The module is really imported, because a wheel built for another torch version
    can be installed and still fail to load.
    """
    try:
        importlib.import_module(module)
    except Exception as exc:  # binary mismatches raise OSError and others, not ImportError
        return f"{type(exc).__name__}: {exc}"
    return None


def get_capabilities() -> dict[str, bool]:
    """Report which optional PyG extensions import, plus the flags derived from them.

    Returns:
        One entry per name in ``PYG_EXTENSIONS``, then ``neighbor_sampling_available``
        and ``pyg_random_walk_available``.
    """
    found = {name: import_error(name) is None for name in PYG_EXTENSIONS}
    found["neighbor_sampling_available"] = found["pyg_lib"] or found["torch_sparse"]
    found["pyg_random_walk_available"] = found["pyg_lib"] or found["torch_cluster"]
    return found


def _version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "not installed"


def get_versions() -> dict[str, str]:
    """Return the versions of Python, torch, PyTorch Geometric and OGB."""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_geometric": _version("torch_geometric"),
        "ogb": _version("ogb"),
    }


def format_report() -> str:
    """Return the full environment report as printable text."""
    lines = [f"Platform: {platform.platform()}", "", "Versions"]
    lines += [f"  {name}: {version}" for name, version in get_versions().items()]
    ogb_error = import_error("ogb")
    if ogb_error:
        lines.append(f"  ogb import failed: {ogb_error}")

    lines += [
        "",
        "Accelerators",
        f"  cuda_available: {torch.cuda.is_available()}",
        f"  mps_available: {torch.backends.mps.is_available()}",
        "",
        "Optional PyG extensions",
    ]
    for name in PYG_EXTENSIONS:
        error = import_error(name)
        status = f"OK ({_version(name.replace('_', '-'))})" if error is None else error
        lines.append(f"  {name}: {status}")

    capabilities = get_capabilities()
    lines += ["", "Capability flags"]
    lines += [
        f"  {flag}: {capabilities[flag]}"
        for flag in ("neighbor_sampling_available", "pyg_random_walk_available")
    ]
    return "\n".join(lines)
