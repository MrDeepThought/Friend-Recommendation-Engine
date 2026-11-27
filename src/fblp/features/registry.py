"""The registry of link features: ``{name, family, directed_only, fn}`` per column."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Feature:
    """One link feature column.

    Attributes:
        name: Column name.
        family: Group the feature belongs to, used for timing and importance plots.
        directed_only: Whether it only makes sense on a directed graph.
        fn: Takes a batch of pairs (:class:`fblp.features.link.PairBatch`) and returns one
            value per pair.
    """

    name: str
    family: str
    directed_only: bool
    fn: Callable[[Any], np.ndarray]


class FeatureRegistry:
    """An ordered collection of uniquely named features."""

    def __init__(self, features: Iterable[Feature] = ()) -> None:
        self._features: dict[str, Feature] = {}
        for feature in features:
            self.add(feature)

    def add(self, feature: Feature) -> None:
        """Register a feature.

        Raises:
            ValueError: If the name is taken.
        """
        if feature.name in self._features:
            raise ValueError(f"Feature {feature.name!r} is already registered")
        self._features[feature.name] = feature

    def __getitem__(self, name: str) -> Feature:
        return self._features[name]

    def __contains__(self, name: object) -> bool:
        return name in self._features

    def __iter__(self) -> Iterator[Feature]:
        return iter(self._features.values())

    def __len__(self) -> int:
        return len(self._features)

    def names(self, directed: bool = True) -> list[str]:
        """Return every name; with ``directed=False``, only those valid on undirected graphs."""
        return [f.name for f in self if directed or not f.directed_only]

    def select(self, names: Sequence[str]) -> list[Feature]:
        """Return the features with the given names, in that order.

        Raises:
            ValueError: If the list is empty, repeats a name or holds an unknown one.
        """
        unknown = [name for name in names if name not in self]
        if unknown:
            raise ValueError(f"Unknown link features {unknown}; choose from {self.names()}")
        if not names or len(set(names)) != len(names):
            raise ValueError("The link feature list must be non-empty and without repeats")
        return [self[name] for name in names]
