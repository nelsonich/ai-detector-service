"""The served model, stored as plain JSON (no pickle, no sklearn).

Two kinds, both written by ``detector.train``: ``lr`` is a logistic regression (mean, scale,
coef, intercept), ``hgb`` is gradient boosting (a baseline and trees as parallel lists).
Each carries one threshold per language and the typical human value of every feature.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(os.environ.get("MODEL_PATH", "models/model.json"))


@dataclass(frozen=True, eq=False)
class Model:
    """What every kind of model has; ``raw_scores`` is the part that differs."""

    version: str
    languages: tuple[str, ...]
    features: tuple[str, ...]
    thresholds: dict[str, float]
    human_median: np.ndarray

    @staticmethod
    def load(path: Path = DEFAULT_PATH) -> "Model":
        """Read a model written by ``detector.train``."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("log_features") or raw.get("language_features"):
            raise ValueError("experimental model: the service takes the plain features only")
        languages = tuple(raw["languages"])
        common = {
            "version": raw["version"], "languages": languages,
            "features": tuple(raw["features"]),
            # Older files have one threshold for all languages.
            "thresholds": raw.get("thresholds") or dict.fromkeys(languages, raw["threshold"]),
            "human_median": np.array(raw["human_median"], dtype=float),
        }
        if raw.get("kind", "lr") == "hgb":
            return TreeModel(**common, baseline=raw["baseline"],
                             trees=tuple(Tree.from_json(tree) for tree in raw["trees"]))
        return LinearModel(**common, mean=np.array(raw["mean"]), scale=np.array(raw["scale"]),
                           coef=np.array(raw["coef"]), intercept=raw["intercept"])

    def vector(self, values: dict[str, float]) -> np.ndarray:
        """Feature values in the order the model was trained on."""
        return np.array([values[name] for name in self.features], dtype=float)

    def probability(self, values: dict[str, float]) -> float:
        """The AI probability of one sample."""
        return float(self.probabilities(self.vector(values)[None, :])[0])

    def probabilities(self, rows: np.ndarray) -> np.ndarray:
        """The AI probability of every row of feature values."""
        return 1 / (1 + np.exp(-self.raw_scores(rows)))

    def raw_scores(self, rows: np.ndarray) -> np.ndarray:
        """Log-odds of every row."""
        raise NotImplementedError


@dataclass(frozen=True, eq=False)
class LinearModel(Model):
    """Logistic regression on standardised features."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def raw_scores(self, rows: np.ndarray) -> np.ndarray:
        return (rows - self.mean) / self.scale @ self.coef + self.intercept


@dataclass(frozen=True, eq=False)
class Tree:
    """One regression tree; node 0 is the root, every array is indexed by node."""

    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray
    is_leaf: np.ndarray
    missing_left: np.ndarray

    @classmethod
    def from_json(cls, raw: dict) -> "Tree":
        return cls(feature=np.array(raw["feature"], dtype=int),
                   threshold=np.array(raw["threshold"], dtype=float),
                   left=np.array(raw["left"], dtype=int),
                   right=np.array(raw["right"], dtype=int),
                   value=np.array(raw["value"], dtype=float),
                   is_leaf=np.array(raw["is_leaf"], dtype=bool),
                   missing_left=np.array(raw["missing_left"], dtype=bool))

    def predict(self, rows: np.ndarray) -> np.ndarray:
        """The leaf value every row ends in."""
        node = np.zeros(len(rows), dtype=int)
        index = np.arange(len(rows))
        while (inner := ~self.is_leaf[node]).any():
            at, row = node[inner], index[inner]
            x = rows[row, self.feature[at]]
            # sklearn's rule: left when x <= threshold; a missing value goes where it was told.
            go_left = np.where(np.isnan(x), self.missing_left[at], x <= self.threshold[at])
            node[inner] = np.where(go_left, self.left[at], self.right[at])
        return self.value[node]


@dataclass(frozen=True, eq=False)
class TreeModel(Model):
    """Gradient boosting: the baseline plus one leaf value per tree."""

    baseline: float
    trees: tuple[Tree, ...]

    def raw_scores(self, rows: np.ndarray) -> np.ndarray:
        return self.baseline + sum(tree.predict(rows) for tree in self.trees)
