"""Score a trained model file on DroidCollection's test part, once, at the very end.

    python -m detector.test_run data/experiments/hgb.json [--write]

Training no longer looks at test (``train --skip-test``); this prints the same report as
training did (overall, per language, per source) for a model file of either kind, using its
own thresholds. ``--write`` stores the numbers as ``test_metrics`` in the file.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from detector import data
from detector.model import LANGUAGE_PREFIX
from detector.train import breakdown, design, extract_features, report, table_row


def lr_probability(model: dict, x: np.ndarray) -> np.ndarray:
    """Logistic regression stored as mean, scale, coef and intercept."""
    z = (x - np.array(model["mean"])) / np.array(model["scale"]) @ np.array(model["coef"])
    return 1 / (1 + np.exp(-(z + model["intercept"])))


def hgb_probability(model: dict, x: np.ndarray) -> np.ndarray:
    """Gradient boosting stored as trees: baseline plus one leaf value per tree."""
    raw = np.full(len(x), float(model["baseline"]))
    for tree in model["trees"]:
        feature, threshold = np.array(tree["feature"]), np.array(tree["threshold"])
        left, right = np.array(tree["left"]), np.array(tree["right"])
        leaf, missing_left = np.array(tree["is_leaf"]), np.array(tree["missing_left"])
        node = np.zeros(len(x), dtype=int)
        active = ~leaf[node]
        while active.any():
            rows = np.flatnonzero(active)
            at = node[rows]
            value = x[rows, feature[at]]
            go_left = np.where(np.isnan(value), missing_left[at], value <= threshold[at])
            node[rows] = np.where(go_left, left[at], right[at])
            active[rows] = ~leaf[node[rows]]
        raw += np.array(tree["value"])[node]
    return 1 / (1 + np.exp(-raw))


def score(model: dict, frame, raw) -> np.ndarray:
    """Probabilities for the rows of ``frame`` (``raw``: their extracted features)."""
    language_features = model.get("language_features", [])
    names = [n for n in model["features"] if not n.startswith(LANGUAGE_PREFIX)]
    x = design(raw, frame["language"], names, model.get("log_features", []), language_features)
    if list(x.columns) != list(model["features"]):
        raise SystemExit("the model's features do not match the extracted ones")
    x = x.to_numpy(dtype=float)
    kind = model.get("kind", "lr")
    return hgb_probability(model, x) if kind == "hgb" else lr_probability(model, x)


def thresholds_per_row(model: dict, frame) -> np.ndarray:
    """The model's own threshold for every row's language."""
    common = model.get("threshold")
    own = model.get("thresholds") or {}
    return np.array([own.get(language, common) for language in frame["language"]], dtype=float)


def main() -> None:
    """Load the model and the test part, score, print and optionally store the report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/droid"))
    parser.add_argument("--write", action="store_true",
                        help="store the numbers as test_metrics in the model file")
    args = parser.parse_args()

    text = args.model.read_text(encoding="utf-8")
    model = json.loads(text)
    training = model.get("training", {})
    test = data.load_droid(args.data, data.TEST, training.get("eval_per_group", 1000),
                           training.get("seed", 42))
    scores = score(model, test, extract_features(test))
    metrics = report(test, scores, thresholds_per_row(model, test))

    print(json.dumps(metrics, indent=2))
    name = model.get("version", args.model.stem)
    print("| Variant | Part | AUC | Human flagged | Worst language | Plain AI | Adversarial |")
    print("|---|---|---|---|---|---|---|")
    print(table_row(name, "test", metrics))
    breakdown(f"{name}, test: source", metrics["by_source"])
    breakdown(f"{name}, test: language", metrics["by_language"])
    if args.write:
        model["test_metrics"] = metrics
        indent = None if model.get("kind") == "hgb" else 2
        args.model.write_text(json.dumps(model, indent=indent) + "\n", encoding="utf-8")
        print(f"test_metrics written to {args.model}")


if __name__ == "__main__":
    main()
