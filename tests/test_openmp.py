"""XGBoost next to PyTorch (spec 05)."""

import os
import subprocess
import sys

import pytest

from fblp.utils import openmp

# Everything that uses an OpenMP runtime, in one process: it segfaults on macOS without the
# guard, so it runs in a child process.
PROGRAM = """
import fblp
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from fblp.utils.openmp import import_xgboost

x = np.random.default_rng(0).random((50000, 20))
y = (x[:, 0] > 0.5).astype(int)
a = torch.rand(1500, 1500)
(a @ a).sum()
threads = torch.get_num_threads()
xgboost = import_xgboost()
model = xgboost.XGBClassifier(n_estimators=30, n_jobs=-1).fit(x, y)
model.predict_proba(x)
HistGradientBoostingClassifier(max_iter=3).fit(x, y)
(a @ a).sum()
torch.sigmoid(a).sum()
import_xgboost().XGBClassifier(n_estimators=5).fit(x, y)
assert torch.get_num_threads() == threads
print("finished")
"""


def test_xgboost_runs_next_to_torch_and_sklearn():
    environment = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    done = subprocess.run(
        [sys.executable, "-c", PROGRAM],
        capture_output=True,
        text=True,
        timeout=180,
        env=environment,
    )

    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().endswith("finished")


@pytest.mark.parametrize("previous", [None, "3"])
def test_the_thread_variable_is_restored(monkeypatch, previous):
    seen = []
    monkeypatch.setattr(openmp, "_ready", False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delitem(sys.modules, "xgboost", raising=False)
    # A stand-in, so that nothing is imported unguarded into the test process.
    monkeypatch.setattr(openmp.importlib, "import_module", lambda name: name)
    monkeypatch.setattr(
        openmp, "_start_runtime", lambda module: seen.append(os.environ["OMP_NUM_THREADS"])
    )
    if previous is None:
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", previous)

    assert openmp.import_xgboost() == "xgboost"
    assert seen == ["1"]
    assert os.environ.get("OMP_NUM_THREADS") == previous


def test_an_earlier_unguarded_import_is_reported(monkeypatch):
    monkeypatch.setattr(openmp, "_ready", False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "xgboost", object())

    with pytest.raises(RuntimeError, match="imported before"):
        openmp.import_xgboost()


def test_other_systems_just_import(monkeypatch):
    stand_in = object()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "xgboost", stand_in)

    assert openmp.import_xgboost() is stand_in
