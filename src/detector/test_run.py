"""Score a trained model file on DroidCollection's test part, once, at the very end.

    python -m detector.test_run data/experiments/hgb.json [--write]
    python -m detector.test_run data/experiments/hgb.json --samples data/demo.jsonl

Training does not look at test unless asked (``train --with-test``); this prints the same report as
training did (overall, per language, per source) for a model file of either kind, using its
own thresholds. ``--write`` stores the numbers as ``test_metrics`` in the file.
``--samples`` scores a file of labelled samples instead of test (the ``detector.evaluate``
format: ``language``, ``code``, ``label`` human/ai, optional ``group``), so a model the
service cannot load yet can be tried on the demo set.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from detector import data
from detector.prepare import MIN_CODE_CHARS, prepare
from detector.train import (
    LANGUAGE_PREFIX,
    breakdown,
    design,
    extract_features,
    report,
    table_row,
)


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


def read_samples(path: Path, languages: list[str]) -> pd.DataFrame:
    """Labelled samples as the frame ``report`` expects; unsupported or short code is left out.

    A group naming human-like or adversarial AI counts as adversarial, other AI as plain.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    frame = pd.DataFrame(rows)
    frame["language"] = frame["language"].str.lower()
    frame["code"] = [prepare(code, language)
                     for code, language in zip(frame["code"], frame["language"])]
    group = frame.get("group", pd.Series("", index=frame.index)).fillna("").str.lower()
    adversarial = group.str.contains("humanlike|adversarial|human_like")
    frame["kind"] = np.where(frame["label"] == "human", data.HUMAN,
                             np.where(adversarial, data.ADVERSARIAL, data.AI))
    keep = frame["language"].isin(languages) & (frame["code"].str.strip().str.len()
                                                >= MIN_CODE_CHARS)
    if (~keep).any():
        print(f"left out (language not supported or code too short): {int((~keep).sum())}")
    return frame[keep].reset_index(drop=True)


def main() -> None:
    """Load the model and the test part, score, print and optionally store the report."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/droid"))
    parser.add_argument("--write", action="store_true",
                        help="store the numbers as test_metrics in the model file")
    parser.add_argument("--samples", type=Path, default=None,
                        help="score this labelled JSON-lines file instead of the test part")
    args = parser.parse_args()
    if args.samples and args.write:
        parser.error("--write stores test numbers; it cannot be used with --samples")

    text = args.model.read_text(encoding="utf-8")
    model = json.loads(text)
    training = model.get("training", {})
    if args.samples:
        test = read_samples(args.samples, model["languages"])
    else:
        test = data.load_droid(args.data, data.TEST, training.get("eval_per_group", 1000),
                               training.get("seed", 42))
    scores = score(model, test, extract_features(test))
    metrics = report(test, scores, thresholds_per_row(model, test))

    print(json.dumps(metrics, indent=2))
    name = model.get("version", args.model.stem)
    part = args.samples.name if args.samples else "test"
    print("| Variant | Part | AUC | Human flagged | Worst language | Plain AI | Adversarial |")
    print("|---|---|---|---|---|---|---|")
    print(table_row(name, part, metrics))
    if "by_source" in metrics:
        breakdown(f"{name}, {part}: source", metrics["by_source"])
    breakdown(f"{name}, {part}: language", metrics["by_language"])
    if args.write:
        model["test_metrics"] = metrics
        indent = None if model.get("kind") == "hgb" else 2
        args.model.write_text(json.dumps(model, indent=indent) + "\n", encoding="utf-8")
        print(f"test_metrics written to {args.model}")


if __name__ == "__main__":
    main()
