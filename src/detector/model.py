"""The served model: a logistic regression stored as plain JSON (no pickle, no sklearn)."""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(os.environ.get("MODEL_PATH", "models/model.json"))


@dataclass(frozen=True)
class Model:
    """Coefficients, scaling and the decision threshold chosen on validation data."""

    version: str
    languages: tuple[str, ...]
    features: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coef: tuple[float, ...]
    intercept: float
    threshold: float
    human_median: tuple[float, ...]

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "Model":
        """Read a model written by ``detector.train``."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(version=raw["version"], languages=tuple(raw["languages"]),
                   features=tuple(raw["features"]), mean=tuple(raw["mean"]),
                   scale=tuple(raw["scale"]), coef=tuple(raw["coef"]),
                   intercept=raw["intercept"], threshold=raw["threshold"],
                   human_median=tuple(raw["human_median"]))

    def score(self, values: dict[str, float]) -> tuple[float, dict[str, float]]:
        """Return the AI probability and every feature's share of the log-odds.

        A positive share pushed the answer towards AI, a negative one towards human.
        """
        shares = {name: coef * (values[name] - mean) / scale
                  for name, mean, scale, coef
                  in zip(self.features, self.mean, self.scale, self.coef)}
        logit = self.intercept + sum(shares.values())
        return 1 / (1 + math.exp(-logit)), shares
