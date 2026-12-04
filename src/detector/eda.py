
from pathlib import Path
import re

import matplotlib.pyplot as plt
import pandas as pd

from detector.prepare import prepare, MIN_CODE_CHARS
from detector.data import _origin, KINDS, LANGUAGES

DATA_DIR = Path("data/droid")


def load_raw_data():
    files = sorted(DATA_DIR.glob("train-*.parquet"))
    frames = []

    for file in files:
        df = pd.read_parquet(file)
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    df = load_raw_data()

    print("\n===== DATASET OVERVIEW =====")
    print("Total samples:", len(df))

    print("\n===== LABEL DISTRIBUTION =====")
    print(df["Label"].value_counts())

    print("\n===== LANGUAGE DISTRIBUTION =====")
    print(df["Language"].value_counts())

    print("\n===== SOURCE DISTRIBUTION =====")
    print(df["Source"].value_counts())

    print("\n===== SOURCE GROUPING =====")
    df["origin"] = df["Source"].apply(_origin)
    print(df["origin"].value_counts(dropna=False))

    print("\n===== LABEL BY ORIGIN =====")
    print(pd.crosstab(df["origin"], df["Label"]))

    print("\n===== DATA CLEANING ANALYSIS =====")

    analysis_df = pd.DataFrame({
        "code": df["Code"].fillna(""),
        "language": df["Language"].map(LANGUAGES),
        "origin": df["Source"].apply(_origin),
        "kind": df["Label"].map(KINDS),
    })

    analysis_df = analysis_df.dropna(
        subset=["language", "origin", "kind"]
    ).copy()

    print("Supported samples:", len(analysis_df))

    analysis_df["code"] = [
        prepare(code, language)
        for code, language in zip(
            analysis_df["code"], analysis_df["language"]
        )
    ]

    short_mask = (
        analysis_df["code"].str.strip().str.len() < MIN_CODE_CHARS
    )

    print("Too short:", short_mask.sum())
    analysis_df = analysis_df[~short_mask].copy()

    normalized = analysis_df["code"].map(
        lambda code: re.sub(r"\s+", "", code)
    )

    duplicate_mask = normalized.duplicated()

    print("Duplicates:", duplicate_mask.sum())

    analysis_df = analysis_df[~duplicate_mask].copy()

    print("Final samples after cleaning:", len(analysis_df))

    print("\n===== CODE LENGTH ANALYSIS =====")

    analysis_df["n_chars"] = analysis_df["code"].str.len()
    analysis_df["n_lines"] = analysis_df["code"].str.count("\n") + 1

    print(
        analysis_df.groupby("kind")[["n_chars", "n_lines"]]
        .describe()
        .round(2)
    )

    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)

    print("\n===== GENERATING CHARTS =====")

    plt.figure(figsize=(10, 6))

    for kind in analysis_df["kind"].unique():
        subset = analysis_df[analysis_df["kind"] == kind]
        plt.hist(
            subset["n_chars"],
            bins=50,
            alpha=0.5,
            label=kind
        )

    plt.title("Code Length Distribution by Type")
    plt.xlabel("Number of Characters")
    plt.ylabel("Number of Samples")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "code_length_distribution.png")
    plt.close()

    average_lengths = analysis_df.groupby("kind")["n_chars"].mean()

    plt.figure(figsize=(8, 5))
    average_lengths.plot(kind="bar")
    plt.title("Average Code Length by Type")
    plt.xlabel("Code Type")
    plt.ylabel("Average Number of Characters")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_dir / "average_code_length.png")
    plt.close()

    print("Charts saved in reports/")
