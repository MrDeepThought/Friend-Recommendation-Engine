"""End-to-end training of a GNN encoder and its decoder (spec 06, section 3.4).

Training reads ``train_mp`` and the training pairs. Every epoch is scored with Protocol R on
the **validation** ranking set, whose embeddings come from ``val_mp``; the best epoch is kept.
Nothing here reads test data: :class:`GNNScorer` embeds whatever split the evaluation
protocols ask it for.

Two modes share the loop. ``full_batch`` encodes the whole training graph at every step.
``neighbor`` samples a subgraph around each batch of pairs, for graphs that don't fit.
"""

import copy
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader

from fblp.data.build import save_id_map
from fblp.data.negatives import draw_training_rows
from fblp.data.split import LinkSplits
from fblp.eval import metrics
from fblp.eval.protocols import ranking_ranks
from fblp.features.store import FeatureStore, set_split
from fblp.models.decoder import HeuristicScaler, LinkDecoder
from fblp.models.gnn import ATTENTION_CONVS, GNNEncoder
from fblp.utils.device import get_device
from fblp.utils.env import get_capabilities

logger = logging.getLogger(__name__)

MODES = ("full_batch", "neighbor")
CLASSIFIER = "mlp_head"
SELECT_METRIC = "val/ranking/mrr"
_ENCODER_KEYS = ("conv", "hidden_dim", "num_layers", "alpha", "dropout", "heads")
_CHECKPOINT = "model.pt"
_SCALER = "scaler.pkl"
_GIB = 1024**3


class LinkPredictor(nn.Module):
    """A GNN encoder and the decoder that scores pairs of its embeddings."""

    def __init__(self, encoder: GNNEncoder, decoder: LinkDecoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder


def architecture(model_cfg: DictConfig) -> dict[str, Any]:
    """Return the settings of ``cfg.model`` that define the network, as plain values."""
    names = (*_ENCODER_KEYS, "attention_dropout", "decoder")
    values = OmegaConf.to_container(model_cfg, resolve=True)
    return {name: values[name] for name in names}


def build_model(arch: Mapping[str, Any], in_channels: int, n_heuristics: int) -> LinkPredictor:
    """Return an untrained model for ``in_channels`` node features.

    Args:
        arch: From :func:`architecture`.
        in_channels: Number of node features.
        n_heuristics: Link heuristics the decoder takes; 0 for none.
    """
    encoder = GNNEncoder(
        in_channels,
        attention_dropout=arch["attention_dropout"],
        **{name: arch[name] for name in _ENCODER_KEYS},
    )
    decoder = LinkDecoder(arch["hidden_dim"], n_heuristics, **arch["decoder"])
    return LinkPredictor(encoder, decoder)


# --- scoring ---------------------------------------------------------------------


class GNNScorer:
    """A GNN as a :class:`fblp.eval.protocols.LinkScorer`.

    A split's embeddings are computed once, on that split's message-passing graph and node
    features, and reused until :meth:`reset`. Scores are the decoder's logits: the same order
    as probabilities, without confident ones rounding to 1 and tying.

    Args:
        model: The trained (or training) model, already on ``device``.
        splits: Gives the graph of each split.
        store: Gives node features and, for a decoder with heuristics, link features.
        scaler: Scales the heuristics; ``None`` if the decoder takes none.
        device: Where the model runs.
        score_batch_size: Pairs decoded at once.
        chunk_size: Embed layer by layer in chunks of this many nodes; ``None`` encodes the
            whole graph in one pass.
    """

    def __init__(
        self,
        model: LinkPredictor,
        splits: LinkSplits,
        store: FeatureStore,
        scaler: HeuristicScaler | None,
        device: torch.device,
        *,
        score_batch_size: int = 65536,
        chunk_size: int | None = None,
    ) -> None:
        self.model = model
        self.splits = splits
        self.store = store
        self.scaler = scaler
        self.device = device
        self.score_batch_size = score_batch_size
        self.chunk_size = chunk_size
        self._embeddings: dict[str, Tensor] = {}
        self._heuristics: dict[str, tuple[np.ndarray, Tensor]] = {}

    def reset(self) -> None:
        """Forget the embeddings, after the weights have changed."""
        self._embeddings.clear()

    @torch.no_grad()
    def embeddings(self, split: str) -> Tensor:
        """Return the ``[N, H]`` embeddings of a split's graph, on the model's device."""
        if split not in self._embeddings:
            self.model.eval()
            x = self.store.node_features(split).to(self.device)
            edges = self.splits.mp(split)
            if self.chunk_size is None:
                z = self.model.encoder(x, edges.to(self.device))
            else:
                z = self.model.encoder.inference(x, edges, self.chunk_size)
            self._embeddings[split] = z
        return self._embeddings[split]

    def _scaled_heuristics(self, split: str, pairs: np.ndarray, setname: str) -> Tensor | None:
        """Return the scaled heuristics of a set, on the CPU and kept for the next call."""
        if self.scaler is None:
            return None
        cached = self._heuristics.get(setname)
        if cached is None or not np.array_equal(cached[0], pairs):
            table = self.store.link_features(split, pairs, setname)
            values = table[self.scaler.feature_names].to_numpy()
            cached = (np.array(pairs), torch.from_numpy(self.scaler.transform(values)))
            self._heuristics[setname] = cached
        return cached[1]

    @torch.no_grad()
    def query_scorer(
        self, split: str, pairs: np.ndarray, setname: str
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Prepare a set and return a function that scores any of its rows.

        Embeddings and heuristics are ready when it returns, so timing the function measures
        the decoder alone.

        Raises:
            ValueError: If the set doesn't belong to the split.
        """
        if set_split(setname) != split:
            # Scoring a set with another split's embeddings would leak edges.
            raise ValueError(f"Set {setname!r} belongs to {set_split(setname)!r}, not {split!r}")
        z = self.embeddings(split)
        h = self._scaled_heuristics(split, pairs, setname)
        index = torch.from_numpy(np.array(pairs, dtype=np.int64))

        @torch.no_grad()
        def score(rows: np.ndarray) -> np.ndarray:
            self.model.eval()
            chosen = torch.from_numpy(np.asarray(rows, dtype=np.int64))
            chunks = []
            for part in chosen.split(self.score_batch_size):
                src, dst = index[part].to(self.device).unbind(1)
                extra = None if h is None else h[part].to(self.device)
                chunks.append(self.model.decoder(z[src], z[dst], extra).cpu())
            return torch.cat(chunks).numpy() if chunks else np.empty(0, dtype=np.float32)

        return score

    def score(self, split: str, pairs: np.ndarray, setname: str) -> np.ndarray:
        """Return one logit per pair of the named set, higher meaning more likely an edge."""
        return self.query_scorer(split, pairs, setname)(np.arange(len(pairs)))


# --- memory ----------------------------------------------------------------------


def attention_memory_gb(num_edges: int, hidden_dim: int, num_layers: int, factor: float) -> float:
    """Estimate the memory of attention over every edge: ``E x H x 4 bytes x L x factor``."""
    return num_edges * hidden_dim * 4 * num_layers * factor / _GIB


def check_memory(
    cfg: DictConfig, num_edges: int, num_nodes: int, device: torch.device
) -> dict[str, float]:
    """Log the size of the training graph and stop a run that wouldn't fit.

    Only an attention model in ``full_batch`` mode on MPS is stopped.

    Returns:
        ``train_mp_edges``, ``num_nodes`` and ``attention_gb`` (the estimate).

    Raises:
        RuntimeError: If the estimate is above ``trainer.memory.limit_gb``.
    """
    memory = cfg.trainer.memory
    estimate = attention_memory_gb(
        num_edges, cfg.model.hidden_dim, cfg.model.num_layers, memory.factor
    )
    attention = cfg.model.conv in ATTENTION_CONVS
    logger.info(
        "Training graph: |train_mp| = %d, N = %d, estimated attention memory %.2f GB%s",
        num_edges,
        num_nodes,
        estimate,
        "" if attention else " (not used by this model)",
    )
    full_batch = cfg.trainer.mode == "full_batch"
    if attention and full_batch and device.type == "mps" and estimate > memory.limit_gb:
        raise RuntimeError(
            f"Estimated attention memory {estimate:.1f} GB is above trainer.memory.limit_gb="
            f"{memory.limit_gb} on MPS. Use a smaller data.graph_sample.n_nodes (for every "
            "model, so that the comparison stays fair) or trainer.mode=neighbor."
        )
    return {"train_mp_edges": num_edges, "num_nodes": num_nodes, "attention_gb": estimate}


# --- training pairs --------------------------------------------------------------


@dataclass(frozen=True)
class TrainingPairs:
    """The balanced training set: every positive, then as many negatives.

    Attributes:
        pairs: ``[P, 2]`` pairs.
        labels: ``[P]`` float labels.
        heuristics: ``[P, K]`` scaled heuristics, or ``None``.
        n_pos: Number of positives, which come first.
    """

    pairs: Tensor
    labels: Tensor
    heuristics: Tensor | None
    n_pos: int


def training_pairs(
    splits: LinkSplits,
    store: FeatureStore,
    seed: int,
    log1p_columns: list[str] | None,
) -> tuple[TrainingPairs, HeuristicScaler | None]:
    """Return the training pairs every compared model uses, and the fitted scaler.

    The pairs come from :func:`fblp.data.negatives.draw_training_rows`: the same positives and
    the same seeded draw from the negative pool as the classical models.

    Args:
        splits: The splits.
        store: Gives the heuristics of the training pool.
        seed: Seed of the negative draw.
        log1p_columns: ``None`` for a model without heuristics. Otherwise the columns the
            scaler compresses; the scaler is fitted on the **whole** training pool.
    """
    n_pos = splits.train_pos.size(1)
    rows, labels = draw_training_rows(n_pos, splits.train_neg_pool.size(1), seed)
    pool = store.set_pairs("train_pool")
    heuristics, scaler = None, None
    if log1p_columns is not None:
        table = store.link_features("train", pool, "train_pool")
        values = table[store.link_feature_names].to_numpy(dtype=np.float64)
        scaler = HeuristicScaler(store.link_feature_names, log1p_columns).fit(values)
        heuristics = torch.from_numpy(scaler.transform(values[rows]))
    data = TrainingPairs(
        torch.from_numpy(pool[rows]), torch.from_numpy(labels).float(), heuristics, n_pos
    )
    return data, scaler


# --- epochs ----------------------------------------------------------------------


class _Step:
    """One optimiser step on a batch of logits, keeping the epoch's mean loss."""

    def __init__(self, model: nn.Module, optimiser: torch.optim.Optimizer, grad_clip: float):
        self.model = model
        self.optimiser = optimiser
        self.grad_clip = grad_clip
        self.total = 0.0
        self.count = 0

    def __call__(self, logits: Tensor, labels: Tensor) -> None:
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        self.optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimiser.step()
        self.total += loss.item() * len(labels)
        self.count += len(labels)

    def mean(self) -> float:
        """Return the mean loss since the last call."""
        value = self.total / max(self.count, 1)
        self.total, self.count = 0.0, 0
        return value


def full_batch_epoch(
    model: LinkPredictor,
    graph: tuple[Tensor, Tensor, Tensor],
    data: TrainingPairs,
    step: _Step,
    batch_size: int,
    generator: torch.Generator,
) -> None:
    """Pass over the training positives once, in balanced label batches.

    Args:
        model: The model.
        graph: Node features, edges and reversed edges of the training graph, on the device.
        data: The training pairs.
        step: Applies the loss.
        batch_size: Pairs per step, half positives and half negatives.
        generator: Shuffles the pairs.
    """
    x, edges, reversed_edges = graph
    device = x.device
    half = max(batch_size // 2, 1)
    positives = torch.randperm(data.n_pos, generator=generator)
    negatives = data.n_pos + torch.randperm(len(data.labels) - data.n_pos, generator=generator)
    for pos, neg in zip(positives.split(half), negatives.split(half), strict=True):
        rows = torch.cat([pos, neg])
        z = model.encoder(x, edges, reversed_edges)
        src, dst = data.pairs[rows].to(device).unbind(1)
        h = None if data.heuristics is None else data.heuristics[rows].to(device)
        step(model.decoder(z[src], z[dst], h), data.labels[rows].to(device))


def neighbor_loader(
    x: Tensor, edge_index: Tensor, data: TrainingPairs, settings: DictConfig
) -> LinkNeighborLoader:
    """Return batches of training pairs with sampled neighbourhoods.

    Sampling runs on the undirected view of the graph. ``edge_direction`` tells which sampled
    edges carry a message from an in-neighbour (0) and which from an out-neighbour (1), and
    ``input_id`` the rows of ``data`` in a batch, so that heuristics line up with the pairs.
    The negatives are the ones in ``data``: the loader samples none of its own.
    """
    num_edges = edge_index.size(1)
    graph = Data(
        x=x,
        edge_index=torch.cat([edge_index, edge_index.flip(0)], dim=1),
        edge_direction=torch.arange(2).repeat_interleave(num_edges).to(torch.int8),
        num_nodes=x.size(0),
    )
    return LinkNeighborLoader(
        graph,
        num_neighbors=list(settings.num_neighbors),
        edge_label_index=data.pairs.t().contiguous(),
        edge_label=data.labels,
        batch_size=settings.batch_size,
        shuffle=True,
        num_workers=settings.num_workers,
    )


def neighbor_epoch(
    model: LinkPredictor,
    loader: LinkNeighborLoader,
    data: TrainingPairs,
    step: _Step,
    device: torch.device,
) -> None:
    """Pass over every training pair once, one sampled subgraph per batch."""
    for batch in loader:
        rows = batch.input_id
        batch = batch.to(device)
        inward = batch.edge_direction == 0
        z = model.encoder(batch.x, batch.edge_index[:, inward], batch.edge_index[:, ~inward])
        src, dst = batch.edge_label_index
        h = None if data.heuristics is None else data.heuristics[rows.cpu()].to(device)
        step(model.decoder(z[src], z[dst], h), batch.edge_label)


# --- training --------------------------------------------------------------------


@dataclass
class GNNResult:
    """A trained model: the weights of the best validation epoch, and how it got there.

    Attributes:
        scorer: The model behind the scoring interface; holds the model and the scaler.
        history: One row per epoch: ``epoch``, ``train/loss``, ``val/ranking/mrr``,
            ``seconds``.
        best_epoch: Epoch of the kept weights.
        val_mrr: Its validation ranking MRR.
        arch: The network settings, from :func:`architecture`.
        mode: ``full_batch`` or ``neighbor``.
        device: Device used.
        memory: From :func:`check_memory`.
        seconds: Time spent training, validation included.
    """

    scorer: GNNScorer
    history: pd.DataFrame
    best_epoch: int
    val_mrr: float
    arch: dict[str, Any]
    mode: str
    device: str
    memory: dict[str, float]
    seconds: float

    @property
    def model(self) -> LinkPredictor:
        return self.scorer.model

    @property
    def scaler(self) -> HeuristicScaler | None:
        return self.scorer.scaler

    def params(self) -> dict[str, Any]:
        """Return the settings and outcome of the run in one flat record, for display."""
        return {
            **{name: self.arch[name] for name in ("hidden_dim", "num_layers", "alpha")},
            "mode": self.mode,
            "device": self.device,
            "best_epoch": self.best_epoch,
            "epochs": len(self.history),
        }


def _check_trainer(cfg: DictConfig) -> None:
    mode = cfg.trainer.mode
    if mode not in MODES:
        raise ValueError(f"Unknown trainer.mode {mode!r}; use one of {MODES}")
    if cfg.eval.select_metric != SELECT_METRIC:
        raise ValueError(f"GNNs are selected on eval.select_metric={SELECT_METRIC} only")
    if cfg.trainer.max_epochs < 1 or cfg.trainer.patience < 1:
        raise ValueError("trainer.max_epochs and trainer.patience must be positive")
    if mode == "neighbor":
        if not get_capabilities()["neighbor_sampling_available"]:
            raise RuntimeError("trainer.mode=neighbor needs pyg-lib or torch-sparse")
        fanout = len(cfg.trainer.neighbor.num_neighbors)
        if fanout != cfg.model.num_layers:
            raise ValueError(
                f"trainer.neighbor.num_neighbors needs one entry per layer: {fanout} given, "
                f"model.num_layers={cfg.model.num_layers}"
            )


def train_gnn(
    cfg: DictConfig,
    splits: LinkSplits,
    store: FeatureStore,
    on_epoch: Callable[[dict[str, float]], None] | None = None,
) -> GNNResult:
    """Train the configured GNN and keep its best validation epoch.

    Args:
        cfg: A config with ``model=graphsage`` or ``model=gatv2``. ``use_heuristics`` adds
            the link heuristics to the decoder; nothing else changes.
        splits: The splits.
        store: Their features.
        on_epoch: Called with each epoch's history row.

    Returns:
        The model with the weights of the best epoch.

    Raises:
        ValueError: If the trainer config is invalid.
        RuntimeError: If the memory guard stops the run, the loss diverges, or no epoch
            gives a finite validation MRR.
    """
    _check_trainer(cfg)
    settings = cfg.trainer
    device = get_device(cfg.model.device or cfg.device)
    logger.info("Training %s on %s in %s mode", cfg.model.name, device, settings.mode)
    memory = check_memory(cfg, splits.train_mp.size(1), splits.num_nodes, device)

    log1p = list(cfg.model.heuristic_log1p) if cfg.use_heuristics else None
    if log1p is not None:
        listed = set(cfg.link_features.features)
        if unknown := [name for name in log1p if name not in listed]:
            raise ValueError(f"model.heuristic_log1p names unknown features: {unknown}")
    data, scaler = training_pairs(splits, store, cfg.seed, log1p)
    x = store.node_features("train")
    for split in ("train", "val"):  # computed before the clock starts
        store.node_features(split)

    start = time.perf_counter()
    arch = architecture(cfg.model)
    n_heuristics = 0 if scaler is None else len(scaler.feature_names)
    model = build_model(arch, x.size(1), n_heuristics).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay
    )
    step = _Step(model, optimiser, settings.grad_clip)
    neighbor = settings.mode == "neighbor"
    scorer = GNNScorer(
        model,
        splits,
        store,
        scaler,
        device,
        score_batch_size=settings.score_batch_size,
        chunk_size=settings.neighbor.eval_chunk_size if neighbor else None,
    )
    if neighbor:
        loader = neighbor_loader(x, splits.train_mp, data, settings.neighbor)

        def run_epoch() -> None:
            neighbor_epoch(model, loader, data, step, device)

    else:
        graph = (
            x.to(device),
            splits.train_mp.to(device),
            splits.train_mp.flip(0).to(device),
        )
        generator = torch.Generator().manual_seed(int(cfg.seed))

        def run_epoch() -> None:
            batch_size = settings.full_batch.label_batch_size
            full_batch_epoch(model, graph, data, step, batch_size, generator)

    history: list[dict[str, float]] = []
    best_state, best_epoch, best_mrr = None, 0, -np.inf
    for epoch in range(1, settings.max_epochs + 1):
        began = time.perf_counter()
        model.train()
        run_epoch()
        loss = step.mean()
        if not np.isfinite(loss):
            raise RuntimeError(f"The training loss became {loss} in epoch {epoch}")

        scorer.reset()
        ranks = ranking_ranks(scorer, "val", splits.ranking["val"])["all"]
        record = {
            "epoch": epoch,
            "train/loss": loss,
            SELECT_METRIC: metrics.mrr(ranks),
            "seconds": round(time.perf_counter() - began, 3),
        }
        history.append(record)
        if record[SELECT_METRIC] > best_mrr:
            best_epoch, best_mrr = epoch, record[SELECT_METRIC]
            best_state = copy.deepcopy(model.state_dict())
        logger.info(
            "Epoch %d: loss %.4f, val MRR %.4f (best %.4f at %d) in %.1f s",
            epoch,
            loss,
            record[SELECT_METRIC],
            best_mrr,
            best_epoch,
            record["seconds"],
        )
        if on_epoch is not None:
            on_epoch(record)
        if epoch - best_epoch >= settings.patience:
            logger.info("Early stopping: no better epoch in %d", settings.patience)
            break

    if best_state is None:
        raise RuntimeError("No epoch gave a finite validation MRR")
    model.load_state_dict(best_state)
    scorer.reset()
    return GNNResult(
        scorer=scorer,
        history=pd.DataFrame(history),
        best_epoch=best_epoch,
        val_mrr=best_mrr,
        arch=arch,
        mode=settings.mode,
        device=str(device),
        memory=memory,
        seconds=round(time.perf_counter() - start, 3),
    )


# --- checkpoints -----------------------------------------------------------------


def save_checkpoint(folder: str | Path, result: GNNResult, store: FeatureStore) -> Path:
    """Save a trained model for serving.

    ``model.pt`` holds the weights, the network settings and what standardises node features;
    ``scaler.pkl`` scales the heuristics (models that use them only); ``id_map.npy`` maps raw
    node IDs; ``history.csv`` is the training curve. The caller adds ``config.yaml``.

    Returns:
        The path of ``model.pt``.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    scaler = result.scaler
    payload = {
        "state_dict": {name: v.cpu() for name, v in result.model.state_dict().items()},
        "architecture": result.arch,
        "in_channels": result.model.encoder.input.in_features,
        "n_heuristics": result.model.decoder.n_heuristics,
        "node_feature_names": list(store.node_feature_names),
        "node_statistics": store.node_statistics(),
        "link_feature_names": [] if scaler is None else list(scaler.feature_names),
        "best_epoch": result.best_epoch,
        "val_mrr": float(result.val_mrr),
        "data_key": store.splits.meta.get("data_key"),
        "features_key": store.features_key,
    }
    torch.save(payload, folder / _CHECKPOINT)
    if scaler is not None:
        joblib.dump(scaler, folder / _SCALER)
    save_id_map(folder, store.splits)
    result.history.to_csv(folder / "history.csv", index=False)
    return folder / _CHECKPOINT


def load_checkpoint(
    folder: str | Path, device: str | torch.device = "cpu"
) -> tuple[LinkPredictor, HeuristicScaler | None, dict[str, Any]]:
    """Load a model written by :func:`save_checkpoint`, in evaluation mode.

    ``scaler.pkl`` is a pickle: only load folders this project wrote itself.

    Returns:
        The model, its heuristic scaler (``None`` without heuristics) and the rest of the
        checkpoint.
    """
    folder = Path(folder)
    payload = torch.load(folder / _CHECKPOINT, map_location="cpu", weights_only=True)
    model = build_model(payload["architecture"], payload["in_channels"], payload["n_heuristics"])
    model.load_state_dict(payload.pop("state_dict"))
    scaler = joblib.load(folder / _SCALER) if payload["n_heuristics"] else None
    return model.to(device).eval(), scaler, payload
