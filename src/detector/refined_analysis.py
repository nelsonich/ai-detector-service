from collections import defaultdict
from pathlib import Path

import pandas as pd

from detector.analyzer import Analyzer
from detector.data import LANGUAGES
from detector.model import Model

DATA_DIR = Path("data/droid")
OUTPUT_DIR = Path("reports")


def main():
    analyzer = Analyzer(Model.load())

    total = 0
    supported = 0
    flagged = 0
    too_short = 0
    unsupported_language = 0

    by_language = defaultdict(lambda: {
        "total": 0,
        "supported": 0,
        "flagged": 0,
        "too_short": 0,
    })

    files = sorted(DATA_DIR.glob("train-*.parquet"))

    for file in files:
        print(f"Processing {file.name}...")

        df = pd.read_parquet(
            file,
            columns=["Code", "Language", "Label"]
        )

        refined = df[df["Label"] == "MACHINE_REFINED"]

        for _, row in refined.iterrows():
            total += 1

            raw_language = row["Language"]
            language = LANGUAGES.get(raw_language)

            if language is None:
                unsupported_language += 1
                continue

            stats = by_language[language]
            stats["total"] += 1

            code = "" if pd.isna(row["Code"]) else str(row["Code"])

            verdict = analyzer.analyze(code, language)

            if not verdict["supported"]:
                if verdict["unsupported_reason"] == "too_short":
                    too_short += 1
                    stats["too_short"] += 1
                else:
                    unsupported_language += 1
                continue

            supported += 1
            stats["supported"] += 1

            if verdict["flagged"]:
                flagged += 1
                stats["flagged"] += 1

    OUTPUT_DIR.mkdir(exist_ok=True)

    print("\n===== MACHINE_REFINED ANALYSIS =====")
    print("Total refined samples:", total)
    print("Supported samples:", supported)
    print("Flagged as AI:", flagged)
    print("Too short:", too_short)
    print("Unsupported language:", unsupported_language)

    rate = flagged / supported * 100 if supported else 0

    print(f"Flagged rate: {rate:.2f}%")
    print("\n===== RESULTS BY LANGUAGE =====")

    results = []

    for language, stats in sorted(by_language.items()):
        rate = (
            stats["flagged"] / stats["supported"] * 100
            if stats["supported"] else 0
        )

        results.append({
            "language": language,
            **stats,
            "flagged_rate_percent": round(rate, 2),
        })

        print(
            f"{language}: "
            f"{stats['flagged']}/{stats['supported']} "
            f"({rate:.2f}%)"
        )

    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "refined_analysis.csv",
        index=False
    )

    print("\nResults saved to reports/refined_analysis.csv")


if __name__ == "__main__":
    main()
