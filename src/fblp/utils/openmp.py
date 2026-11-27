"""Let XGBoost run in the same process as PyTorch on macOS.

The macOS wheels of PyTorch and XGBoost each load their own copy of the OpenMP runtime
(``libomp``): PyTorch the one it ships, XGBoost the Homebrew one. With both running thread
teams, XGBoost segfaults or hangs. Limiting **XGBoost's** runtime to one thread avoids it,
and leaves the threading of PyTorch and scikit-learn as it was.

A runtime reads ``OMP_NUM_THREADS`` when it starts, so the variable is only set while
XGBoost's runtime is being created, after PyTorch's is already loaded.
"""

import importlib
import os
import sys
from types import ModuleType

_VARIABLE = "OMP_NUM_THREADS"
_ready = False


def _start_runtime(xgboost: ModuleType) -> None:
    """Run the smallest possible fit, which creates XGBoost's OpenMP runtime."""
    data = xgboost.DMatrix([[0.0], [1.0]], label=[0.0, 1.0])
    xgboost.train({"verbosity": 0}, data, num_boost_round=1)


def import_xgboost() -> ModuleType:
    """Import XGBoost safely. Use this instead of ``import xgboost`` everywhere.

    On macOS XGBoost is single-threaded afterwards. Elsewhere this is a plain import.

    Returns:
        The ``xgboost`` module.

    Raises:
        RuntimeError: On macOS, if XGBoost was already imported some other way: its threads
            can no longer be limited, and the first fit could crash the process.
    """
    global _ready
    if sys.platform != "darwin" or _ready:
        return importlib.import_module("xgboost")
    if "xgboost" in sys.modules:
        raise RuntimeError(
            "xgboost was imported before fblp.utils.openmp.import_xgboost(), which can crash "
            "this process on macOS. Restart it and remove the direct 'import xgboost'."
        )
    # Both have to start their own runtimes with the normal thread count.
    importlib.import_module("torch")
    importlib.import_module("sklearn.ensemble")

    previous = os.environ.get(_VARIABLE)
    os.environ[_VARIABLE] = "1"
    try:
        xgboost = importlib.import_module("xgboost")
        _start_runtime(xgboost)
    finally:
        if previous is None:
            os.environ.pop(_VARIABLE, None)
        else:
            os.environ[_VARIABLE] = previous
    _ready = True
    return xgboost
