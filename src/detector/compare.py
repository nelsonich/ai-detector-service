"""Compare model variants on dev in one table: ``python -m detector.compare``.

Rows: a random baseline (what DummyClassifier amounts to: AUC 0.5), logistic regression on
10 and 29 features with and without adversarial training code, gradient boosting on 29
features and on 35 (29 + one 0/1 column per language). Thresholds are chosen per language on
dev human code (5% flagged); the boosting rows are repeated with thresholds chosen on
competitive-programming human code only. Test is never loaded.

Features are extracted once per distinct sample, so this is about as slow as one training run.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from detector import data
from detector.features import FeatureExtractor
from detector.train import CHART_FEATURES, LANGUAGE_PREFIX, choose_threshold, design, fit, report

SOURCES = ["ATCODER", "CODEFORCES", "LEETCODE", "STARCODER", "TACO", "THEVAULT"]


class FeatureCache:
    """Extract features once per (code, language), however many samples share them."""

    def __init__(self) -> None:
        self.extractor = FeatureExtractor()
        self.rows: dict[tuple[str, str], dict[str, float]] = {}

    def __call__(self, frame: pd.DataFrame) -> pd.DataFrame:
        keys = list(zip(frame["code"], frame["language"]))
        for key in keys:
            if key not in self.rows:
                self.rows[key] = self.extractor.extract(*key)
        return pd.DataFrame([self.rows[key] for key in keys], index=frame.index)


def thresholds(dev: pd.DataFrame, scores: np.ndarray, max_fpr: float,
               origin: str | None = None) -> np.ndarray:
    """One threshold per language, chosen on dev human code (optionally of one origin)."""
    human = (dev["kind"] == data.HUMAN).to_numpy()
    pool = human & (dev["origin"] == origin).to_numpy() if origin else human
    per_language = {}
    for language in dev["language"].unique():
        own = (dev["language"] == language).to_numpy()
        # A language without human code of that origin falls back to all its human code.
        chosen = pool & own if (pool & own).any() else human & own
        per_language[language] = choose_threshold(scores[chosen], max_fpr)
    return dev["language"].map(per_language).to_numpy(dtype=float)


def main() -> None:
    """Train every variant, score dev and print one Markdown table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/droid"))
    parser.add_argument("--per-group", type=int, default=5000)
    parser.add_argument("--eval-per-group", type=int, default=1000)
    parser.add_argument("--max-fpr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/experiments/compare.json"))
    args = parser.parse_args()

    trains = {adversarial: data.load_droid(args.data, data.TRAIN, args.per_group, args.seed,
                                           adversarial=adversarial)
              for adversarial in (True, False)}
    dev = data.load_droid(args.data, data.DEV, args.eval_per_group, args.seed)
    features = FeatureCache()
    raw_dev = features(dev)
    raw_trains = {adversarial: features(frame) for adversarial, frame in trains.items()}
    all_names = list(raw_dev.columns)
    languages = sorted(dev["language"].unique())

    variants = [  # name, classifier, features, language columns, adversarial training
        ("LR, 10 features, no adversarial", "lr", CHART_FEATURES, False, False),
        ("LR, 10 features", "lr", CHART_FEATURES, False, True),
        ("LR, 29 features, no adversarial", "lr", all_names, False, False),
        ("LR, 29 features (served now)", "lr", all_names, False, True),
        ("HGB, 29 features", "hgb", all_names, False, True),
        ("HGB, 35 inputs (29 + language)", "hgb", all_names, True, True),
    ]
    rows = []
    rng = np.random.default_rng(args.seed)
    random_scores = rng.random(len(dev))
    rows.append(("Random baseline (DummyClassifier)", "all",
                 report(dev, random_scores, thresholds(dev, random_scores, args.max_fpr))))
    for name, classifier, names, with_language, adversarial in variants:
        train, raw_train = trains[adversarial], raw_trains[adversarial]
        language_columns = languages if with_language else []
        x_train = design(raw_train, train["language"], names, [], language_columns)
        x_dev = design(raw_dev, dev["language"], names, [], language_columns)
        assert list(x_dev.columns) == names + [LANGUAGE_PREFIX + n for n in language_columns]
        is_ai = (train["kind"] != data.HUMAN).to_numpy()
        scaler, model = fit(x_train.to_numpy(dtype=float), is_ai, classifier, args.seed)
        x = x_dev.to_numpy(dtype=float)
        scores = model.predict_proba(x if scaler is None else scaler.transform(x))[:, 1]
        rows.append((name, "all", report(dev, scores, thresholds(dev, scores, args.max_fpr))))
        if classifier == "hgb":
            rows.append((name, "cp only", report(dev, scores,
                                                 thresholds(dev, scores, args.max_fpr, "cp"))))
        print(f"done: {name}", flush=True)

    def pct(value: float | None) -> str:
        return "-" if value is None else f"{value:.0%}"

    print(f"\nDev, thresholds per language for {args.max_fpr:.0%} of human code flagged "
          "(on all human dev code, or on competitive-programming human code only).\n")
    print("| Model | Thresholds on | AUC | Plain AI | Adversarial | Human flagged | "
          + " | ".join(f"FPR {source}" for source in SOURCES) + " |")
    print("|---|---|---|---|---|---|" + "---|" * len(SOURCES))
    for name, rule, m in rows:
        per_source = m["by_source"]
        print(f"| {name} | {rule} | {m['auc']:.3f} | {pct(m['recall_plain'])} "
              f"| {pct(m['recall_adversarial'])} | {pct(m['false_positive_rate'])} | "
              + " | ".join(pct(per_source.get(source, {}).get("false_positive_rate"))
                           for source in SOURCES) + " |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps([{"model": n, "thresholds_on": r, "dev": m}
                                    for n, r, m in rows], indent=2) + "\n", encoding="utf-8")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
