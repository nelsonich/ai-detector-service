"""The served model: a logistic regression stored as plain JSON (no pickle, no sklearn).

Optional parts, all absent in older model files:

- ``log_features``: features taken as ``log(1 + x)`` before scaling (long-tailed counts);
- ``language_features``: languages that get a 0/1 column named ``lang_<language>``;
- ``thresholds``: one threshold per language; ``threshold`` is used for the rest.
"""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(os.environ.get("MODEL_PATH", "models/model.json"))
LANGUAGE_PREFIX = "lang_"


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
    log_features: tuple[str, ...] = ()
    language_features: tuple[str, ...] = ()
    thresholds: tuple[tuple[str, float], ...] = ()

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "Model":
        """Read a model written by ``detector.train``."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(version=raw["version"], languages=tuple(raw["languages"]),
                   features=tuple(raw["features"]), mean=tuple(raw["mean"]),
                   scale=tuple(raw["scale"]), coef=tuple(raw["coef"]),
                   intercept=raw["intercept"], threshold=raw["threshold"],
                   human_median=tuple(raw["human_median"]),
                   log_features=tuple(raw.get("log_features", ())),
                   language_features=tuple(raw.get("language_features", ())),
                   thresholds=tuple(sorted(raw.get("thresholds", {}).items())))

    def threshold_for(self, language: str | None) -> float:
        """The threshold for one language, or the common one."""
        return dict(self.thresholds).get(language, self.threshold)

    def inputs(self, values: dict[str, float], language: str | None = None) -> dict[str, float]:
        """Feature values as the model sees them: log-transformed, with language columns."""
        out = dict(values)
        for name in self.log_features:
            out[name] = math.log1p(max(out[name], 0.0))
        for other in self.language_features:
            out[LANGUAGE_PREFIX + other] = float(language == other)
        return out

    def score(self, values: dict[str, float],
              language: str | None = None) -> tuple[float, dict[str, float]]:
        """Return the AI probability and every feature's share of the log-odds.

        A positive share pushed the answer towards AI, a negative one towards human.
        """
        inputs = self.inputs(values, language)
        shares = {name: coef * (inputs[name] - mean) / scale
                  for name, mean, scale, coef
                  in zip(self.features, self.mean, self.scale, self.coef)}
        logit = self.intercept + sum(shares.values())
        return 1 / (1 + math.exp(-logit)), shares
