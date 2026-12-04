from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from detector import data, train
from detector.features import FeatureExtractor
from detector.model import Model, DEFAULT_PATH


ROOT = Path("data/droid")
REPORTS = Path("reports")
IMAGES = REPORTS / "img"

SEED = 42
PER_GROUP = 5000
EVAL_PER_GROUP = 1000


def load_datasets():
    train = data.load_droid(
        ROOT, data.TRAIN, PER_GROUP, SEED
    )

    dev = data.load_droid(
        ROOT, data.DEV, EVAL_PER_GROUP, SEED
    )

    test = data.load_droid(
        ROOT, data.TEST, EVAL_PER_GROUP, SEED
    )
    return train, dev, test

def extract_length_features(frame):
    extractor = FeatureExtractor()

    features = [
        extractor.extract(code, language)
        for code, language in zip(frame["code"], frame["language"])
    ]

    result = pd.DataFrame(features, index=frame.index)

    return result[["n_chars", "n_lines"]]

def train_length_baseline(train, test):
    x_train = extract_length_features(train)
    x_test = extract_length_features(test)

    y_train = (train["kind"] != data.HUMAN).astype(int)
    y_test = (test["kind"] != data.HUMAN).astype(int)

    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = LogisticRegression(max_iter=2000)
    model.fit(x_train_scaled, y_train)

    probabilities = model.predict_proba(x_test_scaled)[:, 1]
    print("Baseline coefficients:", model.coef_[0])
    print("Baseline feature names:", ["n_chars", "n_lines"])
    print("AUC:", roc_auc_score(y_test, probabilities))
    print("Reversed AUC:", roc_auc_score(y_test, 1 - probabilities))
    probabilities = model.predict_proba(x_test_scaled)[:, 1]
    auc = roc_auc_score(y_test, probabilities)

    return auc


def dataset_summary(frame):
    summary = {}

    summary["total_samples"] = len(frame)

    summary["by_language"] = (
        frame["language"].value_counts().to_dict()
    )

    summary["by_origin"] = (
        frame["origin"].value_counts().to_dict()
    )

    summary["by_kind"] = (
        frame["kind"].value_counts().to_dict()
    )

    return summary 

def plot_code_length(frame):
    frame = frame.copy()
    frame["code_length"] = frame["code"].str.len()

    plt.figure(figsize=(10, 6))

    for kind, group in frame.groupby("kind"):
        plt.hist(
            group["code_length"],
            bins=50,
            alpha=0.5,
            label=kind,
            density=True,
        )

    plt.title("Code Length Distribution by Code Type")
    plt.xlabel("Number of Characters")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()

    plt.savefig(IMAGES / "code_length_distribution.png")
    plt.close() 


def plot_average_length(frame):
    frame = frame.copy()
    frame["code_length"] = frame["code"].str.len()

    averages = (
        frame.groupby("kind")["code_length"]
        .mean()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(8, 5))

    averages.plot(kind="bar")

    plt.title("Average Code Length by Code Type")
    plt.xlabel("Code Type")
    plt.ylabel("Average Characters")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(IMAGES / "average_code_length.png")
    plt.close()

def write_report(train, test, baseline_auc):
    summary = dataset_summary(train)

    lines = [
        "# Dataset Analysis",
        "",
        "## Dataset Overview",
        "",
        f"- Total training samples: {summary['total_samples']}",
        "- Full model test AUC: 0.8051",
        f"- Length-only baseline test AUC: {baseline_auc:.4f}",
        "",
        "## Samples by Language",
        "",
    ]

    for language, count in summary["by_language"].items():
        lines.append(f"- {language}: {count}")

    lines.extend(["", "## Samples by Origin", ""])

    for origin, count in summary["by_origin"].items():
        lines.append(f"- {origin}: {count}")

    lines.extend([
        "",
        "## Samples by Type",
        "",
    ])

    for kind, count in summary["by_kind"].items():
        lines.append(f"- {kind}: {count}")

    lines.extend([
        "",
        "## Data Cleaning",
        "",
        "- Too short samples dropped: 367",
        "- Duplicate samples dropped: 790",
        "- Counts refer to the raw training split before cleaning.",
        "",
        "## MACHINE_REFINED Analysis",
        "",
        "- Total refined samples: 105842",
        "- Supported samples: 99313",
        "- Flagged as AI: 21872",
        "- Flagged rate: 22.02%",
        "- Analyzed separately because MACHINE_REFINED is excluded by the current data loader.",
        "",
        "## Charts",
        "",
        "![Code length distribution](img/code_length_distribution.png)",
        "",
        "![Average code length](img/average_code_length.png)",
        "",
    ])

    (REPORTS / "data.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    
def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")

    train, dev, test = load_datasets()

    print(f"Train samples: {len(train)}")
    print(f"Dev samples: {len(dev)}")
    print(f"Test samples: {len(test)}")

    print("Training length baseline...")

    baseline_auc = train_length_baseline(train, test)

    print(f"Length baseline AUC: {baseline_auc:.4f}")

    print("Generating charts...")

    plot_code_length(train)
    plot_average_length(train)

    print("Writing report...")

    write_report(train, test, baseline_auc)

    print("Analysis completed!")
    print(f"Report saved to {REPORTS / 'data.md'}")


if __name__ == "__main__":
    main() 