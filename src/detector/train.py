"""Train the model: ``python -m detector.train``.

Steps: balanced samples of DroidCollection's train and dev parts -> cleaning -> features ->
classifier on train -> one threshold per language on dev (at most ``--max-fpr`` of human
code flagged) -> report on dev. The test part is not loaded: it is scored once, for the
final model, with ``python -m detector.test_run`` (or here with ``--with-test``).

Defaults give the served model: gradient boosting on the 29 features, trees exported to
``models/model.json``, and ``tests/golden_predictions.json`` for the service's tests.
Variants (combine freely, write experiments with ``--out data/experiments/<name>.json``):
``--classifier lr`` trains the logistic regression, ``--language-feature`` adds one 0/1
column per language, ``--no-per-language-threshold`` uses one threshold, ``--log-counts``
takes long-tailed counts as log(1 + x), ``--drop-features`` leaves features out,
``--errors`` saves flagged human and missed AI dev samples for reading,
``--threshold-origin cp`` chooses the thresholds on competitive-programming human code only.

Every run also prints dev results per dataset source and the share of flagged dev samples
for which no single feature explains the flag.
"""

import argparse
import json
import math
import re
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
from detector.model import DEFAULT_PATH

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
# Version: kind, number of model inputs, release (lr-29f-2 is the first served model).
RELEASES = {"lr": 2, "hgb": 1}
LANGUAGE_PREFIX = "lang_"
GOLDEN_PATH = Path("tests/golden_predictions.json")
SIZE_FEATURES = ["n_chars", "n_lines", "max_line_length", "avg_line_length"]
ERRORS_PER_SIDE = 20
GOLDEN_SAMPLES = 200
# A flag is "unexplained" when no single feature, set to its human median, lowers the
# probability by at least this much: the teacher would get no reasons.
REASON_MIN_DROP = 0.01
_WHITESPACE = re.compile(r"\s+")


def extract_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row of features per sample, aligned with ``frame``."""
    extractor = FeatureExtractor()
    rows = [extractor.extract(code, language)
            for code, language in zip(frame["code"], frame["language"])]
    return pd.DataFrame(rows, index=frame.index)


def design(features: pd.DataFrame, languages: pd.Series, names: list[str],
           log_features: list[str], language_features: list[str]) -> pd.DataFrame:
    """The matrix the classifier sees.

    The service takes the plain features only: a model with log features or language
    columns is an experiment and cannot be served.
    """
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
    if "source" in frame:
        result["by_source"] = {}
        for source in sorted(frame["source"].dropna().unique()):
            own = (frame["source"] == source).to_numpy()
            result["by_source"][source] = {
                "n_human": int((own & human).sum()), "n_ai": int((own & ai).sum()),
                "n_adversarial": int((own & adversarial).sum()),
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


def breakdown(title: str, part: dict[str, dict]) -> None:
    """Print one Markdown table of per-language or per-source results."""
    def pct(value: float | None) -> str:
        return "-" if value is None else f"{value:.0%}"
    print(f"\n| {title} | AUC | Human flagged | Plain AI | Adversarial |")
    print("|---|---|---|---|---|")
    for name, m in part.items():
        auc = "-" if m["auc"] is None else f"{m['auc']:.3f}"
        print(f"| {name} | {auc} | {pct(m['false_positive_rate'])} | {pct(m['recall_plain'])} "
              f"| {pct(m['recall_adversarial'])} |")


def normalised(codes: pd.Series) -> pd.Series:
    """Code with all whitespace removed, to find copies."""
    return codes.map(lambda code: _WHITESPACE.sub("", code))


def export_trees(classifier: HistGradientBoostingClassifier) -> list[dict]:
    """The fitted trees as plain lists (binary classification: one tree per iteration)."""
    def finite(value: float) -> float:
        return value if math.isfinite(value) else math.copysign(1.7976931348623157e308, value)

    trees = []
    for (predictor,) in classifier._predictors:
        nodes = predictor.nodes
        trees.append({
            "feature": nodes["feature_idx"].tolist(),
            "threshold": [finite(float(v)) for v in nodes["num_threshold"]],
            "left": nodes["left"].tolist(),
            "right": nodes["right"].tolist(),
            "value": nodes["value"].tolist(),
            "is_leaf": [bool(v) for v in nodes["is_leaf"]],
            "missing_left": [bool(v) for v in nodes["missing_go_to_left"]],
        })
    return trees


def exported_probability(baseline: float, trees: list[dict], row: list[float]) -> float:
    """Score one row with exported trees in plain Python, as the service will."""
    raw = baseline
    for tree in trees:
        node = 0
        while not tree["is_leaf"][node]:
            value = row[tree["feature"][node]]
            if math.isnan(value):
                go_left = tree["missing_left"][node]
            else:
                go_left = value <= tree["threshold"][node]
            node = tree["left"][node] if go_left else tree["right"][node]
        raw += tree["value"][node]
    return 1 / (1 + math.exp(-raw))


def unexplained_share(predict, x: np.ndarray, columns: list[str], medians: np.ndarray,
                      flagged: np.ndarray) -> float | None:
    """Share of flagged rows where no single feature at its human median drops the score."""
    rows = x[flagged]
    if not len(rows):
        return None
    base = predict(rows)
    best_drop = np.zeros(len(rows))
    for j, name in enumerate(columns):
        if name.startswith(LANGUAGE_PREFIX):
            continue
        changed = rows.copy()
        changed[:, j] = medians[j]
        best_drop = np.maximum(best_drop, base - predict(changed))
    return round(float((best_drop < REASON_MIN_DROP).mean()), 4)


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
    parser.add_argument("--version", default=None,
                        help="default: <kind>-<inputs>f-<release>, e.g. hgb-29f-1")
    parser.add_argument("--name", default=None, help="variant name in the printed table rows")
    parser.add_argument("--per-group", type=int, default=5000,
                        help="plain AI samples per language and origin in train")
    parser.add_argument("--eval-per-group", type=int, default=1000)
    parser.add_argument("--no-adversarial", action="store_true",
                        help="train without AI code that imitates a human (still tested on it)")
    parser.add_argument("--chart-features", action="store_true",
                        help="use the ten chart-chosen features instead of all of them")
    parser.add_argument("--drop-features", default="",
                        help="comma-separated features to leave out; 'size' means "
                             + ",".join(SIZE_FEATURES))
    parser.add_argument("--log-counts", action="store_true",
                        help="take long-tailed count features as log(1 + x)")
    parser.add_argument("--language-feature", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="add one 0/1 column per language (experiment, not servable)")
    parser.add_argument("--per-language-threshold", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="choose the threshold on dev separately for every language")
    parser.add_argument("--threshold-origin", choices=["all", "cp", "github"], default="all",
                        help="choose thresholds on this dev human code only "
                             "(cp: competitive programming)")
    parser.add_argument("--classifier", choices=["lr", "hgb"], default="hgb",
                        help="lr: logistic regression; hgb: gradient boosting (trees exported)")
    parser.add_argument("--errors", type=Path, default=None,
                        help="write flagged human and missed AI dev samples here (data/...)")
    parser.add_argument("--golden", type=Path, default=None,
                        help="write dev samples with sklearn's probabilities here "
                             f"(default: {GOLDEN_PATH} when writing the served model)")
    parser.add_argument("--with-test", action="store_true",
                        help="also score the test part; by default it is not loaded "
                             "(test_metrics: null) and is scored once, at the end, with "
                             "python -m detector.test_run")
    parser.add_argument("--max-fpr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.golden is None and args.out == DEFAULT_PATH:
        args.golden = GOLDEN_PATH

    train = data.load_droid(args.data, data.TRAIN, args.per_group, args.seed,
                            adversarial=not args.no_adversarial)
    dev = data.load_droid(args.data, data.DEV, args.eval_per_group, args.seed)
    test = (data.load_droid(args.data, data.TEST, args.eval_per_group, args.seed)
            if args.with_test else None)

    raw_train, raw_dev = extract_features(train), extract_features(dev)
    names = CHART_FEATURES if args.chart_features else list(raw_train.columns)
    dropped = {n for part in args.drop_features.split(",") if part
               for n in (SIZE_FEATURES if part == "size" else [part])}
    unknown = dropped - set(names)
    if unknown:
        parser.error(f"unknown features: {sorted(unknown)}")
    names = [n for n in names if n not in dropped]
    log_features = [n for n in COUNT_FEATURES if n in names] if args.log_counts else []
    languages = sorted(train["language"].unique())
    language_features = languages if args.language_feature else []

    def matrix(frame: pd.DataFrame, raw: pd.DataFrame) -> np.ndarray:
        return design(raw, frame["language"], names, log_features,
                      language_features).to_numpy(dtype=float)

    x_train, x_dev = matrix(train, raw_train), matrix(dev, raw_dev)
    columns = names + [LANGUAGE_PREFIX + language for language in language_features]
    version = (args.version
               or f"{args.classifier}-{len(columns)}f-{RELEASES[args.classifier]}")
    is_human = (train["kind"] == data.HUMAN).to_numpy()
    scaler, classifier = fit(x_train, ~is_human, args.classifier, args.seed)

    def predict(x: np.ndarray) -> np.ndarray:
        return classifier.predict_proba(x if scaler is None else scaler.transform(x))[:, 1]

    dev_scores = predict(x_dev)
    dev_human = (dev["kind"] == data.HUMAN).to_numpy()
    if args.threshold_origin != "all":
        dev_human = dev_human & (dev["origin"] == args.threshold_origin).to_numpy()
    threshold = choose_threshold(dev_scores[dev_human], args.max_fpr)
    thresholds = {}
    if args.per_language_threshold:
        for language in languages:
            own = dev_human & (dev["language"] == language).to_numpy()
            if own.any():
                thresholds[language] = round(choose_threshold(dev_scores[own], args.max_fpr), 4)

    def per_row(frame: pd.DataFrame) -> np.ndarray:
        return frame["language"].map(thresholds).fillna(threshold).to_numpy(dtype=float)

    dev_flagged = dev_scores >= per_row(dev)
    dev_metrics = report(dev, dev_scores, per_row(dev))
    test_metrics = without_copies = None
    if test is not None:
        test_scores = predict(matrix(test, extract_features(test)))
        test_metrics = report(test, test_scores, per_row(test))
        # Test samples that copy a training sample (ignoring whitespace) flatter the model.
        copies = normalised(test["code"]).isin(set(normalised(train["code"]))).to_numpy()
        test_unique = test[~copies]
        without_copies = {"n_copies": int(copies.sum()),
                          "metrics": report(test_unique, test_scores[~copies],
                                            per_row(test_unique))}

    # Typical human values in the units the model sees (language columns: 0).
    model_medians = np.median(x_train[is_human], axis=0)
    unexplained = unexplained_share(predict, x_dev, columns, model_medians, dev_flagged)

    if args.errors:
        save_errors(args.errors, dev, dev_scores, dev_flagged, args.seed)

    model = {
        "version": version,
        "kind": args.classifier,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "languages": languages,
        "features": columns,
        "log_features": log_features,
        "language_features": language_features,
        "threshold": round(threshold, 4),
        "thresholds": {language: thresholds.get(language, round(threshold, 4))
                       for language in languages},
        # Typical human values in the original units, for the teacher's reasons.
        "human_median": (np.median(raw_train[names].to_numpy(dtype=float)[is_human], axis=0)
                         .tolist() + [0.0] * len(language_features)),
        "training": {"dataset": "DroidCollection", "max_fpr": args.max_fpr,
                     "per_group": args.per_group, "eval_per_group": args.eval_per_group,
                     "seed": args.seed,
                     "adversarial": not args.no_adversarial,
                     "threshold_origin": args.threshold_origin,
                     "dropped_features": sorted(dropped),
                     "n_train": {kind: int(n) for kind, n
                                 in train["kind"].value_counts().items()}},
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
        "test_without_copies": without_copies,
        "unexplained_flags": unexplained,
    }
    if scaler is not None:
        model |= {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                  "coef": classifier.coef_[0].tolist(),
                  "intercept": float(classifier.intercept_[0])}
    else:
        # Gradient boosting: one threshold per language only ("threshold" is not used).
        del model["threshold"]
        baseline = float(np.ravel(classifier._baseline_prediction)[0])
        trees = export_trees(classifier)
        model |= {"baseline": baseline, "trees": trees}
        # The exported trees must give sklearn's answer, or the service would differ.
        check = x_dev[:: max(1, len(x_dev) // 500)]
        gap = max(abs(exported_probability(baseline, trees, row.tolist()) - p)
                  for row, p in zip(check, predict(check)))
        if gap > 1e-6:
            raise SystemExit(f"exported trees differ from sklearn by {gap:.2e}")
        print(f"exported {len(trees)} trees; largest gap to sklearn on dev: {gap:.1e}")

    if args.golden:
        rng = np.random.default_rng(args.seed)
        picks = rng.choice(len(dev), size=min(GOLDEN_SAMPLES, len(dev)), replace=False)
        golden = [{"features": dict(zip(columns, map(float, x_dev[i]))),
                   "probability": float(dev_scores[i])} for i in sorted(picks)]
        args.golden.parent.mkdir(parents=True, exist_ok=True)
        args.golden.write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8")
        print(f"{len(golden)} golden samples -> {args.golden}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Trees are large: written compactly; a linear model stays readable.
    indent = 2 if scaler is not None else None
    args.out.write_text(json.dumps(model, indent=indent) + "\n", encoding="utf-8")

    name = args.name or args.out.stem
    print("| Variant | Part | AUC | Human flagged | Worst language | Plain AI | Adversarial |")
    print("|---|---|---|---|---|---|---|")
    print(table_row(name, "dev", dev_metrics))
    if test_metrics:
        print(table_row(name, "test", test_metrics))
        print(table_row(name, "test, no copies", without_copies["metrics"]))
    breakdown(f"{name}, dev: source", dev_metrics["by_source"])
    breakdown(f"{name}, dev: language", dev_metrics["by_language"])
    if without_copies:
        print(f"\ntest samples copying a training sample: {without_copies['n_copies']} "
              f"of {len(test)}")
    print(f"flagged dev samples with no single-feature reason (drop < {REASON_MIN_DROP}): "
          f"{'-' if unexplained is None else f'{unexplained:.1%}'}")
    print(f"thresholds (chosen on {args.threshold_origin} human dev code): "
          f"{model['thresholds']} -> {args.out}")


if __name__ == "__main__":
    main()
