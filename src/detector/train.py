"""Train the model: ``python -m detector.train``.

Steps: balanced samples of DroidCollection's train, dev and test parts -> cleaning ->
features -> classifier on train -> threshold on dev (at most ``--max-fpr`` of human code
flagged) -> report on dev and test. Compare variants on dev; test is for the final model.
Writes ``models/model.json`` with the dev and test numbers.

Variants (combine freely, write experiments with ``--out data/experiments/<name>.json``):
``--log-counts`` takes long-tailed counts as log(1 + x), ``--language-feature`` adds one 0/1
column per language, ``--per-language-threshold`` picks a threshold per language,
``--classifier hgb`` tries gradient boosting (metrics only: the service cannot load it yet),
``--errors`` saves flagged human and missed AI dev samples for reading.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from detector import data
from detector.features import FeatureExtractor
from detector.model import DEFAULT_PATH, LANGUAGE_PREFIX

# A smaller set chosen in the research repository from feature charts (``--chart-features``).
CHART_FEATURES = ["blank_line_ratio", "tab_indent_ratio", "avg_cyclomatic_complexity",
                  "comment_char_ratio", "avg_nesting_depth", "avg_function_lines",
                  "decisions_per_statement", "even_indent_ratio", "legacy_constructs_per_line",
                  "n_identifiers"]
# Counts and sizes with a long right tail; ratios and 0/1 features are left as they are.
COUNT_FEATURES = ["n_chars", "n_lines", "avg_line_length", "max_line_length", "avg_indent",
                  "indent_std", "max_nesting_depth", "avg_nesting_depth",
                  "avg_cyclomatic_complexity", "max_cyclomatic_complexity",
                  "avg_function_lines", "n_identifiers", "avg_identifier_length"]
VERSION = "lr-29f-2"
ERRORS_PER_SIDE = 20


def extract_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row of features per sample, aligned with ``frame``."""
    extractor = FeatureExtractor()
    rows = [extractor.extract(code, language)
            for code, language in zip(frame["code"], frame["language"])]
    return pd.DataFrame(rows, index=frame.index)


def design(features: pd.DataFrame, languages: pd.Series, names: list[str],
           log_features: list[str], language_features: list[str]) -> pd.DataFrame:
    """The matrix the classifier sees; the same steps as ``Model.inputs`` in the service."""
    out = features[names].astype(float).copy()
    for name in log_features:
        out[name] = np.log1p(out[name].clip(lower=0))
    for language in language_features:
        out[LANGUAGE_PREFIX + language] = (languages == language).astype(float).to_numpy()
    return out


def fit(x: np.ndarray, is_ai: np.ndarray, classifier: str, seed: int):
    """Fit the scaler (logistic regression only) and the classifier on training rows."""
    if classifier == "hgb":
        return None, HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                    random_state=seed).fit(x, is_ai)
    scaler = StandardScaler().fit(x)
    return scaler, LogisticRegression(max_iter=2000).fit(scaler.transform(x), is_ai)


def choose_threshold(human_scores: np.ndarray, max_fpr: float) -> float:
    """Lowest threshold that flags at most ``max_fpr`` of the given human code."""
    return float(np.quantile(human_scores, 1 - max_fpr))


def report(frame: pd.DataFrame, scores: np.ndarray, threshold: float | np.ndarray) -> dict:
    """Metrics, overall and apart for plain AI and for AI imitating a human.

    ``threshold`` is one number or one per row (per-language thresholds).
    """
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


def table_row(name: str, part: str, metrics: dict) -> str:
    """One Markdown row for the comparison table in ``reports/model.md``."""
    def pct(value: float | None) -> str:
        return "-" if value is None else f"{value:.0%}"
    worst_fpr = max((m["false_positive_rate"] or 0) for m in metrics["by_language"].values())
    return (f"| {name} | {part} | {metrics['auc']:.3f} | {pct(metrics['false_positive_rate'])} "
            f"| {pct(worst_fpr)} | {pct(metrics['recall_plain'])} "
            f"| {pct(metrics['recall_adversarial'])} |")


def save_errors(path: Path, frame: pd.DataFrame, scores: np.ndarray, flagged: np.ndarray,
                seed: int) -> None:
    """Write random flagged human and missed AI samples (JSON lines) for the error review."""
    rng = np.random.default_rng(seed)
    is_human = (frame["kind"] == data.HUMAN).to_numpy()
    picks = []
    for group, mask in (("flagged_human", is_human & flagged),
                        ("missed_ai", ~is_human & ~flagged)):
        rows = np.flatnonzero(mask)
        for i in rng.choice(rows, size=min(ERRORS_PER_SIDE, len(rows)), replace=False):
            picks.append({"group": group, "language": frame["language"].iat[i],
                          "origin": frame["origin"].iat[i], "kind": frame["kind"].iat[i],
                          "probability": round(float(scores[i]), 4),
                          "code": frame["code"].iat[i]})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(pick, ensure_ascii=False) + "\n" for pick in picks)
    print(f"{len(picks)} samples for the error review -> {path}")


def main() -> None:
    """Run the whole training pipeline and write the model file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/droid"),
                        help="directory with the DroidCollection parquet files")
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--name", default=None, help="variant name in the printed table rows")
    parser.add_argument("--per-group", type=int, default=5000,
                        help="plain AI samples per language and origin in train")
    parser.add_argument("--eval-per-group", type=int, default=1000)
    parser.add_argument("--no-adversarial", action="store_true",
                        help="train without AI code that imitates a human (still tested on it)")
    parser.add_argument("--chart-features", action="store_true",
                        help="use the ten chart-chosen features instead of all of them")
    parser.add_argument("--log-counts", action="store_true",
                        help="take long-tailed count features as log(1 + x)")
    parser.add_argument("--language-feature", action="store_true",
                        help="add one 0/1 column per language")
    parser.add_argument("--per-language-threshold", action="store_true",
                        help="choose the threshold on dev separately for every language")
    parser.add_argument("--classifier", choices=["lr", "hgb"], default="lr",
                        help="lr: logistic regression (served); hgb: gradient boosting")
    parser.add_argument("--errors", type=Path, default=None,
                        help="write flagged human and missed AI dev samples here (data/...)")
    parser.add_argument("--max-fpr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.classifier == "hgb" and args.out == DEFAULT_PATH:
        parser.error("the service cannot load --classifier hgb yet; "
                     "pass --out data/experiments/<name>.json")

    train = data.load_droid(args.data, data.TRAIN, args.per_group, args.seed,
                            adversarial=not args.no_adversarial)
    dev = data.load_droid(args.data, data.DEV, args.eval_per_group, args.seed)
    test = data.load_droid(args.data, data.TEST, args.eval_per_group, args.seed)

    raw_train = extract_features(train)
    names = CHART_FEATURES if args.chart_features else list(raw_train.columns)
    log_features = [n for n in COUNT_FEATURES if n in names] if args.log_counts else []
    languages = sorted(train["language"].unique())
    language_features = languages if args.language_feature else []

    def matrix(frame: pd.DataFrame, raw: pd.DataFrame | None = None) -> pd.DataFrame:
        raw = extract_features(frame) if raw is None else raw
        return design(raw, frame["language"], names, log_features, language_features)

    x_train = matrix(train, raw_train)
    columns = list(x_train.columns)
    is_human = (train["kind"] == data.HUMAN).to_numpy()
    scaler, classifier = fit(x_train.to_numpy(), ~is_human, args.classifier, args.seed)

    def scores(frame: pd.DataFrame) -> np.ndarray:
        x = matrix(frame).to_numpy()
        x = x if scaler is None else scaler.transform(x)
        return classifier.predict_proba(x)[:, 1]

    dev_scores, test_scores = scores(dev), scores(test)
    dev_human = (dev["kind"] == data.HUMAN).to_numpy()
    threshold = choose_threshold(dev_scores[dev_human], args.max_fpr)
    thresholds = {}
    if args.per_language_threshold:
        for language in languages:
            own = dev_human & (dev["language"] == language).to_numpy()
            thresholds[language] = round(choose_threshold(dev_scores[own], args.max_fpr), 4)

    def per_row(frame: pd.DataFrame) -> np.ndarray:
        return frame["language"].map(thresholds).fillna(threshold).to_numpy(dtype=float)

    dev_metrics = report(dev, dev_scores, per_row(dev))
    test_metrics = report(test, test_scores, per_row(test))
    if args.errors:
        save_errors(args.errors, dev, dev_scores, dev_scores >= per_row(dev), args.seed)

    model = {
        "version": args.version,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "classifier": args.classifier,
        "languages": languages,
        "features": columns,
        "log_features": log_features,
        "language_features": language_features,
        "threshold": round(threshold, 4),
        "thresholds": thresholds,
        # Typical human values in the original units, for the teacher's reasons.
        "human_median": (np.median(raw_train[names].to_numpy(dtype=float)[is_human], axis=0)
                         .tolist() + [0.0] * len(language_features)),
        "training": {"dataset": "DroidCollection", "max_fpr": args.max_fpr,
                     "per_group": args.per_group, "seed": args.seed,
                     "adversarial": not args.no_adversarial,
                     "n_train": {kind: int(n) for kind, n
                                 in train["kind"].value_counts().items()}},
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
    }
    if scaler is not None:
        model |= {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                  "coef": classifier.coef_[0].tolist(),
                  "intercept": float(classifier.intercept_[0])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dev": dev_metrics, "test": test_metrics}, indent=2))
    name = args.name or args.out.stem
    print("| Variant | Part | AUC | Human flagged | Worst language | Plain AI | Adversarial |")
    print("|---|---|---|---|---|---|---|")
    print(table_row(name, "dev", dev_metrics))
    print(table_row(name, "test", test_metrics))
    print(f"threshold {threshold:.4f} {thresholds or ''} -> {args.out}")


if __name__ == "__main__":
    main()
