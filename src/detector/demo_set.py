"""Pick the demo set from DroidCollection's dev part: ``python -m detector.demo_set``.

Writes ``data/demo.jsonl`` (ignored by git) in the format ``detector.evaluate`` reads:
20 human, 20 plain AI and 20 adversarial samples, half JavaScript and half Python, short
enough to read on a slide. The model has not been trained on the dev part.
"""

import json
from pathlib import Path

from detector import data

ROOT = Path("data/droid")
OUTPUT = Path("data/demo.jsonl")
SEED = 42
PER_LANGUAGE = 10
LANGUAGES = ("javascript", "python")
MIN_LINES, MAX_LINES, MAX_LINE_LENGTH = 20, 60, 100
GROUPS = {data.HUMAN: "human", data.AI: "ai_plain", data.ADVERSARIAL: "ai_humanlike"}
# Adversarial code exists almost only for GitHub, so every group comes from GitHub:
# otherwise the groups would differ in origin as well as in author.
ORIGIN = "github"


def pick() -> list[dict]:
    """Return the demo rows, the same ones on every run."""
    frame = data.load_droid(ROOT, data.DEV, per_group=1000, seed=SEED)
    lines = frame["code"].str.split("\n")
    readable = (lines.str.len().between(MIN_LINES, MAX_LINES)
                & (lines.map(lambda rows: max(map(len, rows))) <= MAX_LINE_LENGTH))
    frame = frame[readable & (frame["origin"] == ORIGIN)]

    rows = []
    for kind, group in GROUPS.items():
        for language in LANGUAGES:
            pool = frame[(frame["kind"] == kind) & (frame["language"] == language)]
            if len(pool) < PER_LANGUAGE:
                raise ValueError(f"only {len(pool)} {language} samples for {group}")
            for code in pool.sample(PER_LANGUAGE, random_state=SEED)["code"]:
                # ``evaluate`` reads the label as "ai" or not; the group keeps the detail.
                rows.append({"language": language, "code": code,
                             "label": "human" if kind == data.HUMAN else "ai",
                             "group": group})
    return rows


def main() -> None:
    """Write the demo file and print how many rows each group has."""
    rows = pick()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    for group in GROUPS.values():
        print(group, sum(row["group"] == group for row in rows))
    print(f"{len(rows)} samples -> {OUTPUT}")


if __name__ == "__main__":
    main()
