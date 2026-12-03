"""Score a local file of labelled code with the served model.

    python -m detector.evaluate data/my_samples.jsonl

One JSON object per line: ``language``, ``code``, ``label`` ("human" or "ai") and an
optional ``group`` (for example the generator) for a breakdown.
The file stays on your machine; only totals are printed. Needs the ``train`` extra.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import roc_auc_score

from detector.analyzer import Analyzer
from detector.model import DEFAULT_PATH, Model


def evaluate(rows: list[dict], analyzer: Analyzer) -> dict:
    """Return AUC, false positive rate and recall, overall and per group."""
    scored = defaultdict(list)
    skipped = 0
    for row in rows:
        verdict = analyzer.analyze(row["code"], row["language"])
        if not verdict["supported"]:
            skipped += 1
            continue
        item = (row["label"] == "ai", verdict["probability"], verdict["flagged"])
        scored["all"].append(item)
        if row.get("group"):
            scored[row["group"]].append(item)

    human = [item for item in scored["all"] if not item[0]]
    result = {"skipped_unsupported": skipped, "groups": {}}
    for name, items in scored.items():
        ai = [item for item in items if item[0]]
        own_human = [item for item in items if not item[0]]
        # A group with one class only (one generator) is compared with all human code.
        against = own_human or human
        entry = {"n_human": len(own_human), "n_ai": len(ai)}
        if own_human:
            entry["false_positive_rate"] = round(sum(f for *_, f in own_human)
                                                 / len(own_human), 4)
        if ai:
            entry["recall"] = round(sum(f for *_, f in ai) / len(ai), 4)
        if ai and against:
            entry["auc"] = round(float(roc_auc_score(
                [1] * len(ai) + [0] * len(against),
                [p for _, p, _ in ai] + [p for _, p, _ in against])), 4)
        result["groups"][name] = entry
    return result


def main() -> None:
    """Read the file, score every row and print the totals."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("samples", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    with open(args.samples, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    print(json.dumps(evaluate(rows, Analyzer(Model.load(args.model))), indent=2))


if __name__ == "__main__":
    main()
