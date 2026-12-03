"""Train the model: ``python -m detector.train``.

Steps: balanced samples of DroidCollection's train, dev and test parts -> cleaning ->
features -> logistic regression on train -> threshold on dev (at most ``--max-fpr`` of
human code flagged) -> report on test. Writes ``models/model.json`` with the test numbers.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from detector import data
from detector.features import FeatureExtractor
from detector.model import DEFAULT_PATH

# A smaller set chosen in the research repository from feature charts (``--chart-features``).
CHART_FEATURES = ["blank_line_ratio", "tab_indent_ratio", "avg_cyclomatic_complexity",
                  "comment_char_ratio", "avg_nesting_depth", "avg_function_lines",
                  "decisions_per_statement", "even_indent_ratio", "legacy_constructs_per_line",
                  "n_identifiers"]
VERSION = "lr-29f-2"


def extract_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row of features per sample, aligned with ``frame``."""
    extractor = FeatureExtractor()
    rows = [extractor.extract(code, language)
            for code, language in zip(frame["code"], frame["language"])]
    return pd.DataFrame(rows, index=frame.index)


def fit(x: np.ndarray, is_ai: np.ndarray) -> tuple[StandardScaler, LogisticRegression]:
    """Fit the scaler and the classifier on training rows."""
    scaler = StandardScaler().fit(x)
    return scaler, LogisticRegression(max_iter=2000).fit(scaler.transform(x), is_ai)


def choose_threshold(human_scores: np.ndarray, max_fpr: float) -> float:
    """Lowest threshold that flags at most ``max_fpr`` of the given human code."""
    return float(np.quantile(human_scores, 1 - max_fpr))


def report(frame: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict:
    """Test metrics, overall and apart for plain AI and for AI imitating a human."""
    kind = frame["kind"].to_numpy()
    human, ai, adversarial = (kind == k for k in (data.HUMAN, data.AI, data.ADVERSARIAL))
    flagged = scores >= threshold

    def auc(positive: np.ndarray, within: np.ndarray | None = None) -> float | None:
        mask = (human | positive) if within is None else (human | positive) & within
        if not positive[mask].any() or positive[mask].all():
            return None
        return round(float(roc_auc_score(positive[mask], scores[mask])), 4)

    def share(mask: np.ndarray) -> float | None:
        return round(float(flagged[mask].mean()), 4) if mask.any() else None

    result = {
        "n_human": int(human.sum()), "n_ai": int(ai.sum()),
        "n_adversarial": int(adversarial.sum()),
        "auc": auc(ai | adversarial),
        "false_positive_rate": share(human),
        "recall": share(ai | adversarial),
        "auc_plain": auc(ai),
        "recall_plain": share(ai),
        "auc_adversarial": auc(adversarial),
        "recall_adversarial": share(adversarial),
        "by_language": {},
    }
    for language in sorted(frame["language"].unique()):
        own = (frame["language"] == language).to_numpy()
        result["by_language"][language] = {
            "auc": auc(ai | adversarial, own),
            "false_positive_rate": share(own & human),
            "recall_plain": share(own & ai),
            "recall_adversarial": share(own & adversarial),
        }
    return result


def main() -> None:
    """Run the whole training pipeline and write the model file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/droid"),
                        help="directory with the DroidCollection parquet files")
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--per-group", type=int, default=5000,
                        help="plain AI samples per language and origin in train")
    parser.add_argument("--eval-per-group", type=int, default=1000)
    parser.add_argument("--no-adversarial", action="store_true",
                        help="train without AI code that imitates a human (still tested on it)")
    parser.add_argument("--chart-features", action="store_true",
                        help="use the ten chart-chosen features instead of all of them")
    parser.add_argument("--max-fpr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = data.load_droid(args.data, data.TRAIN, args.per_group, args.seed,
                            adversarial=not args.no_adversarial)
    dev = data.load_droid(args.data, data.DEV, args.eval_per_group, args.seed)
    test = data.load_droid(args.data, data.TEST, args.eval_per_group, args.seed)

    all_train = extract_features(train)
    features = CHART_FEATURES if args.chart_features else list(all_train.columns)
    x_train = all_train[features].to_numpy(dtype=float)
    is_human = (train["kind"] == data.HUMAN).to_numpy()
    scaler, classifier = fit(x_train, ~is_human)

    def scores(frame: pd.DataFrame) -> np.ndarray:
        x = extract_features(frame)[features].to_numpy(dtype=float)
        return classifier.predict_proba(scaler.transform(x))[:, 1]

    threshold = choose_threshold(scores(dev[dev["kind"] == data.HUMAN]), args.max_fpr)
    metrics = report(test, scores(test), threshold)

    model = {
        "version": args.version,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "languages": sorted(train["language"].unique()),
        "features": features,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
        "threshold": round(threshold, 4),
        "human_median": np.median(x_train[is_human], axis=0).tolist(),
        "training": {"dataset": "DroidCollection", "max_fpr": args.max_fpr,
                     "per_group": args.per_group, "seed": args.seed,
                     "adversarial": not args.no_adversarial,
                     "n_train": {kind: int(n) for kind, n
                                 in train["kind"].value_counts().items()}},
        "test_metrics": metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"threshold {threshold:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
