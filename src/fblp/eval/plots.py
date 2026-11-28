"""Comparison figures for the notebooks, README and blog (spec 04, section 3.6).

Every function returns a ``matplotlib`` figure; :func:`save_figure` writes it as PNG.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.metrics import roc_curve

from fblp.eval import metrics
from fblp.eval.protocols import BINARY_BUCKETS
from fblp.eval.results import pivot_results

# A categorical order checked for colour-vision deficiencies. Never cycled.
SERIES_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
# use_heuristics -> legend label and colour
_HEURISTIC_SERIES = {
    False: ("without heuristics", SERIES_COLORS[0]),
    True: ("with heuristics", SERIES_COLORS[1]),
}
_INK = "#191919"
_MUTED = "#666666"
_GRID = "#e5e5e5"


def _style(ax: Axes, grid_axis: str) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=_GRID, linewidth=0.8)
    ax.tick_params(colors=_MUTED, length=0)
    for name, spine in ax.spines.items():
        spine.set_visible(name == ("left" if grid_axis == "x" else "bottom"))
        spine.set_color(_GRID)


def _comparison(
    results: pd.DataFrame, protocol: str, metric: str, bucket: str, split: str
) -> pd.DataFrame:
    """Pivot one metric of one data split and seed, indexed by a model label."""
    table = pivot_results(protocol, metric, bucket, split=split, results=results)
    if table.empty:
        return table
    runs = {key[:3] for key in table.index}  # dataset, data_key, seed
    if len(runs) > 1:
        raise ValueError(
            f"The results mix {len(runs)} data splits or seeds {sorted(runs)}; "
            "filter them to one (dataset, data_key, seed) before plotting"
        )
    table.index = [
        f"{model} ({classifier})" + ("" if node_features else ", no node features")
        for *_, model, classifier, node_features in table.index
    ]
    return table


def _grouped_bars(ax: Axes, table: pd.DataFrame, models: Sequence[str]) -> None:
    """Draw horizontal bars per model, without and with heuristics, labelled at the tip."""
    height = 0.36
    for use_heuristics, (label, color) in _HEURISTIC_SERIES.items():
        offset = height / 2 if use_heuristics else -height / 2
        positions = np.arange(len(models)) + offset
        if ("value", use_heuristics) not in table.columns:
            continue
        runs = table["n", use_heuristics].reindex(models)
        values = table["value", use_heuristics].reindex(models).to_numpy(dtype=float)
        low, high = (
            table[name, use_heuristics].reindex(models).to_numpy(dtype=float)
            if (name, use_heuristics) in table.columns
            else np.full(len(models), np.nan)
            for name in ("ci_low", "ci_high")
        )
        ax.barh(
            positions,
            np.nan_to_num(values),
            height,
            color=color,
            label=label,
            edgecolor="white",
            linewidth=1.5,
        )
        shown = np.isfinite(low) & np.isfinite(high)
        if shown.any():
            ax.errorbar(
                (low[shown] + high[shown]) / 2,
                positions[shown],
                xerr=(high[shown] - low[shown]) / 2,
                fmt="none",
                ecolor=_INK,
                elinewidth=1,
                capsize=2.5,
            )
        ends = np.fmax(np.nan_to_num(values), high)  # labels go past bar and whisker
        for y, value, end, n in zip(positions, values, ends, runs, strict=True):
            if pd.isna(n):  # this configuration wasn't run
                continue
            text = "undefined" if np.isnan(value) else f"{value:.3f}"
            ax.annotate(
                text,
                (end, y),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=_INK,
            )
    ax.set_yticks(np.arange(len(models)), models)


def _interval_note(*tables: pd.DataFrame) -> str:
    shown = any("ci_low" in table.columns.get_level_values(0) for table in tables)
    return "; whiskers: bootstrap CI" if shown else ""


def _sample_size(table: pd.DataFrame) -> str:
    counts = sorted({int(n) for n in table["n"].to_numpy().ravel() if not pd.isna(n)})
    return " / ".join(f"{n:,}" for n in counts)


def plot_mrr_comparison(results: pd.DataFrame, *, split: str = "test") -> Figure:
    """Plot overall ranking MRR per model, without and with link heuristics.

    Args:
        results: A results table holding one data split and seed.
        split: ``"val"`` or ``"test"``.

    Raises:
        ValueError: If there is nothing to plot, or several data splits or seeds.
    """
    table = _comparison(results, "ranking", "mrr", "all", split)
    if table.empty:
        raise ValueError(f"No {split} ranking MRR rows to plot")
    models = list(table.index)
    figure = Figure(figsize=(8, 1.6 + 0.6 * len(models)), layout="constrained")
    ax = figure.subplots()
    _grouped_bars(ax, table, models)
    ax.invert_yaxis()
    _style(ax, "x")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("MRR (higher is better)", color=_MUTED)
    title = f"Ranking MRR on {split}, n = {_sample_size(table)} queries{_interval_note(table)}"
    figure.suptitle(title, color=_INK, fontsize=11)
    figure.legend(loc="outside lower center", ncols=2, frameon=False)
    return figure


def plot_official_hits(results: pd.DataFrame, *, split: str = "test", k: int = 50) -> Figure:
    """Plot the official OGB Hits@K per model, without and with link heuristics.

    Args:
        results: A results table holding one data split and seed.
        split: ``"val"`` or ``"test"``.
        k: Which Hits@K.

    Raises:
        ValueError: If there is nothing to plot, or several data splits or seeds.
    """
    table = _comparison(results, "ogb_official", f"hits@{k}", "all", split)
    if table.empty:
        raise ValueError(f"No {split} official Hits@{k} rows to plot")
    models = list(table.index)
    figure = Figure(figsize=(8, 1.6 + 0.6 * len(models)), layout="constrained")
    ax = figure.subplots()
    _grouped_bars(ax, table, models)
    ax.invert_yaxis()
    _style(ax, "x")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(f"Hits@{k} (higher is better)", color=_MUTED)
    title = f"Official Hits@{k} on {split}, n = {_sample_size(table)} positives"
    figure.suptitle(title, color=_INK, fontsize=11)
    figure.legend(loc="outside lower center", ncols=2, frameon=False)
    return figure


def plot_edge_years(years: Mapping[str, Mapping[str, int]]) -> Figure:
    """Plot the edge rows of every year, one colour per split.

    Args:
        years: ``{split: {year: rows}}``, as ``meta["years"]`` of an OGB split cache.

    Raises:
        ValueError: If there are no years.
    """
    if not any(years.values()):
        raise ValueError("There are no years to plot")
    figure = Figure(figsize=(9, 3.2), layout="constrained")
    ax = figure.subplots()
    for color, (split, counts) in zip(SERIES_COLORS, years.items(), strict=False):
        found = sorted((int(year), rows) for year, rows in counts.items())
        ax.bar([y for y, _ in found], [rows for _, rows in found], color=color, label=split)
    _style(ax, "y")
    ax.set_xlabel("Year", color=_MUTED)
    ax.set_ylabel("Edge rows", color=_MUTED)
    ax.legend(frameon=False)
    return figure


def plot_auc_by_bucket(results: pd.DataFrame, *, split: str = "test") -> Figure:
    """Plot binary ROC-AUC per model, without and with heuristics, one panel per bucket.

    Args:
        results: A results table holding one data split and seed.
        split: ``"val"`` or ``"test"``.

    Raises:
        ValueError: If there is nothing to plot, or several data splits or seeds.
    """
    tables = {b: _comparison(results, "binary", "roc_auc", b, split) for b in BINARY_BUCKETS}
    tables = {bucket: table for bucket, table in tables.items() if not table.empty}
    if not tables:
        raise ValueError(f"No {split} binary ROC-AUC rows to plot")
    models = sorted({model for table in tables.values() for model in table.index})
    figure = Figure(figsize=(3 + 2.6 * len(tables), 1.8 + 0.6 * len(models)), layout="constrained")
    axes = figure.subplots(1, len(tables), sharey=True, squeeze=False)[0]
    for ax, (bucket, table) in zip(axes, tables.items(), strict=True):
        _grouped_bars(ax, table, models)
        _style(ax, "x")
        ax.axvline(0.5, color=_MUTED, linewidth=0.8)  # chance level
        ax.set_xlim(0, 1.2)
        ax.set_xticks([0, 0.5, 1])
        ax.set_title(f"{bucket}\nn = {_sample_size(table)} pairs", color=_INK, fontsize=10)
    axes[0].invert_yaxis()  # shared, so once for every panel
    note = _interval_note(*tables.values())
    title = f"Binary ROC-AUC on {split} by bucket (line: chance{note})"
    figure.suptitle(title, color=_INK, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    return figure


def plot_roc_curves(curves: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> Figure:
    """Overlay the Protocol B ROC curves of several models.

    Args:
        curves: ``{model label: (labels, scores)}``, e.g. from
            :func:`fblp.eval.protocols.binary_scores`. At most eight.

    Raises:
        ValueError: On no curves, too many of them, or a single-class input.
    """
    if not 0 < len(curves) <= len(SERIES_COLORS):
        raise ValueError(f"Give 1 to {len(SERIES_COLORS)} curves, got {len(curves)}")
    figure = Figure(figsize=(8, 5.5), layout="constrained")
    ax = figure.subplots()
    ax.plot([0, 1], [0, 1], color=_MUTED, linewidth=0.8)
    for color, (name, (labels, scores)) in zip(SERIES_COLORS, curves.items(), strict=False):
        auc = metrics.roc_auc(labels, scores)
        if np.isnan(auc):
            raise ValueError(f"{name}: a ROC curve needs both classes")
        false_positive, true_positive, _ = roc_curve(labels, scores)
        label = f"{name}: AUC {auc:.3f}, n = {len(labels):,}"
        ax.plot(false_positive, true_positive, color=color, linewidth=2, label=label)
    _style(ax, "y")
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate", color=_MUTED)
    ax.set_ylabel("True positive rate", color=_MUTED)
    ax.set_title("ROC curves (diagonal: chance)", color=_INK, fontsize=11)
    figure.legend(loc="outside lower center", frameon=False, fontsize=9)
    return figure


def plot_rank_histogram(ranks: Mapping[str, np.ndarray], n_candidates: int = 100) -> Figure:
    """Plot where each model puts the positive: one panel per model, on a shared scale.

    Args:
        ranks: ``{model label: ranks}``, e.g. ``ranking_ranks(...)["all"]``.
        n_candidates: Candidates per query, the largest possible rank.

    Raises:
        ValueError: On no models or a rank outside ``1..n_candidates``.
    """
    if not ranks:
        raise ValueError("Give at least one model's ranks")
    figure = Figure(figsize=(8, 0.6 + 2.0 * len(ranks)), layout="constrained")
    axes = figure.subplots(len(ranks), 1, sharex=True, sharey=True, squeeze=False)[:, 0]
    width = max(1, n_candidates // 50)
    edges = np.arange(0.5, n_candidates + width, width)
    for ax, (name, values) in zip(axes, ranks.items(), strict=True):
        values = np.asarray(values)
        if not values.size or values.min() < 1 or values.max() > n_candidates:
            raise ValueError(f"{name}: ranks must lie in 1..{n_candidates}")
        weights = np.full(values.size, 1 / values.size)
        ax.hist(
            values,
            bins=edges,
            weights=weights,
            color=SERIES_COLORS[0],
            edgecolor="white",
            linewidth=0.5,
        )
        _style(ax, "y")
        ax.set_title(
            f"{name}: MRR {metrics.mrr(values):.3f}, n = {values.size:,} queries",
            color=_INK,
            fontsize=10,
            loc="left",
        )
    axes[-1].set_xlabel(f"Rank of the real link among {n_candidates} (1 is best)", color=_MUTED)
    figure.supylabel("Share of queries", color=_MUTED, fontsize=10)
    return figure


def plot_feature_importance(
    table: pd.DataFrame, column: str, *, top_k: int = 20, title: str = ""
) -> Figure:
    """Plot the largest values of one importance column, largest on top.

    Args:
        table: A ``feature`` column plus importances, e.g. from
            :func:`fblp.models.classical.importance_table`.
        column: The importance to plot. If ``<column>_std`` exists, it is drawn as whiskers.
        top_k: Number of features shown.
        title: Figure title.

    Raises:
        ValueError: If the column holds no value.
    """
    top = table.dropna(subset=[column]).nlargest(top_k, column)
    if top.empty:
        raise ValueError(f"There are no {column} importances to plot")
    figure = Figure(figsize=(8, 1.2 + 0.28 * len(top)), layout="constrained")
    ax = figure.subplots()
    spread = f"{column}_std"
    ax.barh(
        np.arange(len(top)),
        top[column],
        0.7,
        color=SERIES_COLORS[0],
        xerr=top[spread] if spread in top.columns else None,
        error_kw={"ecolor": _INK, "elinewidth": 1, "capsize": 2},
    )
    ax.set_yticks(np.arange(len(top)), top["feature"])
    ax.invert_yaxis()
    _style(ax, "x")
    ax.set_xlabel(column, color=_MUTED)
    figure.suptitle(title or f"Top {len(top)} features by {column}", color=_INK, fontsize=11)
    return figure


def plot_training_curves(histories: Mapping[str, pd.DataFrame]) -> Figure:
    """Plot the training loss and the validation MRR of every epoch.

    Args:
        histories: ``{model label: history}``, from
            :attr:`fblp.models.train_gnn.GNNResult.history`. At most eight. A dot marks each
            model's best epoch, whose weights are kept.

    Raises:
        ValueError: On no histories or too many of them.
    """
    if not 0 < len(histories) <= len(SERIES_COLORS):
        raise ValueError(f"Give 1 to {len(SERIES_COLORS)} histories, got {len(histories)}")
    figure = Figure(figsize=(10, 4.2), layout="constrained")
    # The validation column is the metric the runs were selected on (spec 07: Hits@50).
    first = next(iter(histories.values()), None)
    columns = [] if first is None else [c for c in first.columns if c.startswith("val/")]
    selected = columns[0] if columns else "val/ranking/mrr"
    label = (
        "Validation ranking MRR"
        if selected == "val/ranking/mrr"
        else f"Validation {selected.rsplit('/', 1)[-1].replace('hits', 'Hits')}"
    )
    panels = (("train/loss", "Training loss (BCE)"), (selected, label))
    axes = figure.subplots(1, len(panels), squeeze=False)[0]
    for ax, (column, title) in zip(axes, panels, strict=True):
        for color, (name, history) in zip(SERIES_COLORS, histories.items(), strict=False):
            ax.plot(history["epoch"], history[column], color=color, linewidth=1.8, label=name)
            if column == selected:
                best = history.loc[history[column].idxmax()]
                ax.plot(best["epoch"], best[column], "o", color=color, markersize=6)
        _style(ax, "y")
        ax.set_title(title, color=_INK, fontsize=10)
        ax.set_xlabel("Epoch", color=_MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    return figure


def plot_feature_histograms(table: pd.DataFrame, columns: Sequence[str]) -> Figure:
    """Plot how a few features are distributed, one panel each, counts on a log scale.

    Raises:
        ValueError: On no columns.
    """
    if not len(columns):
        raise ValueError("Give at least one column")
    per_row = min(3, len(columns))
    n_rows = -(-len(columns) // per_row)
    figure = Figure(figsize=(3.4 * per_row, 2.6 * n_rows), layout="constrained")
    axes = figure.subplots(n_rows, per_row, squeeze=False).ravel()
    for ax, name in zip(axes, columns, strict=False):
        ax.hist(table[name], bins=50, color=SERIES_COLORS[0])
        ax.set_yscale("log")
        _style(ax, "y")
        ax.set_title(name, color=_INK, fontsize=10)
    for ax in axes[len(columns) :]:
        ax.set_axis_off()
    figure.supylabel("Nodes", color=_MUTED, fontsize=10)
    return figure


def save_figure(figure: Figure, name: str, results_dir: str | Path) -> Path:
    """Save a figure as ``<results_dir>/figures/<name>.png`` and return the path.

    Pass ``cfg.paths.results`` as the results folder.
    """
    path = Path(results_dir) / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, facecolor="white")
    return path
