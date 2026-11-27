"""Reading the old pipeline's results (spec 05, 3.3)."""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import REPO_ROOT

from fblp.config import load_cfg
from fblp.eval import legacy

ARCHIVE = REPO_ROOT / "Experiments" / "FB_Models.ipynb"


def fake_notebook(path, text: str):
    cells = [{"cell_type": "code", "outputs": [{"output_type": "stream", "text": [text]}]}]
    path.write_text(json.dumps({"cells": cells}))
    return path


def printed(model: str, shift: float) -> str:
    return (
        f"[{model}] overall test f1 = {0.5 + shift:.4f}\n"
        f"[{model}] [warm] n=90  f1={0.6 + shift:.4f}  auc={0.7 + shift:.4f}\n"
        f"[{model}] [mixed] n=8  f1=0.0000  auc=0.5000\n"
        f"[{model}] [cold] n=2  f1=0.0000\n"
    )


def test_parsing(tmp_path):
    text = "".join(
        printed(name, i / 100)
        for i, name in enumerate(("RandomForest", "XGBoost", "LightGBM", "MLP"))
    )
    table = legacy.load_legacy_results(fake_notebook(tmp_path / "old.ipynb", text))
    rows = table.set_index(["classifier", "bucket"])

    assert len(table) == 12 and set(table["classifier"]) == {"rf", "xgb", "mlp"}  # no LightGBM
    assert rows.loc[("xgb", "warm")].tolist() == [90, 0.61, 0.71]
    assert rows.loc[("mlp", "all"), "n"] == 100 and rows.loc[("mlp", "all"), "f1"] == 0.53
    assert np.isnan(rows.loc[("rf", "cold"), "auc"]) and np.isnan(rows.loc[("rf", "all"), "auc"])


def test_missing_results_are_rejected(tmp_path):
    path = fake_notebook(tmp_path / "old.ipynb", printed("RandomForest", 0))
    with pytest.raises(ValueError, match="one result per classifier"):
        legacy.load_legacy_results(path)


def test_the_archived_notebook_can_be_read():
    assert load_cfg(["model=heuristic"]).model.legacy_results == str(ARCHIVE)
    table = legacy.load_legacy_results(ARCHIVE)

    assert len(table) == 12
    assert table["f1"].between(0, 1).all()
    # The three models were tested on the same pairs.
    assert (table.groupby("bucket")["n"].nunique() == 1).all()


def result_rows(run_id: str, classifier: str, value: float) -> list[dict]:
    return [
        {
            "run_id": run_id,
            "classifier": classifier,
            "split": split,
            "protocol": "binary",
            "bucket": bucket,
            "metric": metric,
            "value": value,
            "n": 10,
        }
        for split in ("val", "test")
        for bucket in ("all", "warm", "mixed", "cold", "lowdeg")
        for metric in ("f1", "roc_auc", "precision")
    ]


def test_comparison(tmp_path):
    old = legacy.load_legacy_results(ARCHIVE)
    results = pd.DataFrame(
        result_rows("old-run", "rf", 0.1)
        + result_rows("new-rf", "rf", 0.2)
        + result_rows("new-mlp", "mlp", 0.3)
    )
    table = legacy.legacy_comparison(results, old, ["new-rf", "new-mlp"])

    assert table.index.get_level_values("classifier").unique().tolist() == ["rf", "mlp"]
    assert table.loc["rf"].index.tolist() == ["all", "warm", "mixed", "cold"]
    assert (table.loc["rf", "f1"] == 0.2).all() and (table.loc["mlp", "roc_auc"] == 0.3).all()
    expected = old.set_index(["classifier", "bucket"]).loc[("rf", "warm")]
    assert table.loc[("rf", "warm"), "legacy_f1"] == expected["f1"]
    assert table.loc[("rf", "warm"), "legacy_n"] == expected["n"]
    with pytest.raises(ValueError, match="no binary test results"):
        legacy.legacy_comparison(results, old, ["unknown"])
    with pytest.raises(ValueError, match="one run per classifier"):
        legacy.legacy_comparison(results, old, ["old-run", "new-rf"])
