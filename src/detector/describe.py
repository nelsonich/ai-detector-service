"""Describe the training sample: ``python -m detector.describe``.

Writes ``reports/data.md`` and the charts in ``reports/img/``. Every number is computed
here from the train and dev parts; the test part is not read.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detector import data
from detector.analyzer import Analyzer
from detector.model import Model
from detector.prepare import MIN_CODE_CHARS, prepare

ROOT = Path("data/droid")
REPORTS = Path("reports")
IMAGES = REPORTS / "img"
SEED = 42
PER_GROUP, EVAL_PER_GROUP = 5000, 1000
REFINED = "MACHINE_REFINED"
KINDS = [data.HUMAN, data.AI, data.ADVERSARIAL]
NAMES = {data.HUMAN: "Human", data.AI: "AI, plain", data.ADVERSARIAL: "AI, adversarial"}
COLORS = {data.HUMAN: "#0072B2", data.AI: "#D55E00", data.ADVERSARIAL: "#009E73"}
LENGTH_LIMIT = 6000


def with_length(frame: pd.DataFrame) -> pd.DataFrame:
    """Add n_chars and n_lines, counted as ``FeatureExtractor`` counts them."""
    out = frame.copy()
    out["n_chars"] = out["code"].str.len()
    out["n_lines"] = out["code"].map(lambda code: len(code.splitlines()) or 1)
    return out


def cleaning_counts() -> dict[str, int]:
    """Count what cleaning drops from the whole train part, before any sampling.

    Applies the rules of ``data.clean`` file by file: the whole part does not fit in memory.
    """
    total = usable = short = duplicates = 0
    seen: set[int] = set()
    for path in sorted(ROOT.glob(f"{data.TRAIN}-*.parquet")):
        total += pq.ParquetFile(path).metadata.num_rows
        frame = data._read(path, sys.maxsize, SEED)
        usable += len(frame)
        for code, language in zip(frame["code"].fillna(""), frame["language"]):
            code = prepare(code, language)
            if len(code.strip()) < MIN_CODE_CHARS:
                short += 1
                continue
            key = hash(data._WHITESPACE.sub("", code))
            duplicates += key in seen
            seen.add(key)
    return {"total": total, "out_of_scope": total - usable, "short": short,
            "duplicates": duplicates, "kept": usable - short - duplicates}


def length_baseline(train: pd.DataFrame, dev: pd.DataFrame) -> dict[str, float]:
    """AUC on dev of a logistic regression that sees only n_chars and n_lines."""
    columns = ["n_chars", "n_lines"]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(train[columns], train["kind"] != data.HUMAN)
    return aucs(dev, model.predict_proba(dev[columns])[:, 1])


def aucs(frame: pd.DataFrame, scores) -> dict[str, float]:
    """AUC against human code: all AI, plain AI only, adversarial AI only."""
    human = (frame["kind"] == data.HUMAN).to_numpy()
    result = {"all": float(roc_auc_score(~human, scores))}
    for kind in (data.AI, data.ADVERSARIAL):
        mask = human | (frame["kind"] == kind).to_numpy()
        result[kind] = float(roc_auc_score(~human[mask], scores[mask]))
    return result


def score(frame: pd.DataFrame, analyzer: Analyzer) -> pd.DataFrame:
    """Add the served model's probability and flag to every row."""
    verdicts = [analyzer.analyze(code, language)
                for code, language in zip(frame["code"], frame["language"])]
    out = frame.copy()
    out["probability"] = [verdict["probability"] for verdict in verdicts]
    out["flagged"] = [verdict["flagged"] for verdict in verdicts]
    return out[[verdict["supported"] for verdict in verdicts]]


def load_refined(languages: tuple[str, ...]) -> pd.DataFrame:
    """Dev samples of human code rewritten by AI; the loader leaves them out of training."""
    frames = []
    for path in sorted(ROOT.glob(f"{data.DEV}-*.parquet")):
        raw = pd.read_parquet(path, columns=["Code", "Language", "Label"])
        raw = raw[raw["Label"] == REFINED]
        frames.append(pd.DataFrame({"code": raw["Code"],
                                    "language": raw["Language"].map(data.LANGUAGES)}))
    frame = pd.concat(frames, ignore_index=True).dropna(subset=["language"])
    return data.clean(frame[frame["language"].isin(languages)])


def plot_length_distribution(train: pd.DataFrame) -> str:
    figure, axis = plt.subplots(figsize=(9, 5))
    for kind in KINDS:
        axis.hist(train.loc[train["kind"] == kind, "n_chars"], bins=60,
                  range=(0, LENGTH_LIMIT), density=True, histtype="step", linewidth=2,
                  color=COLORS[kind], label=NAMES[kind])
    longer = (train["n_chars"] > LENGTH_LIMIT).mean()
    axis.set_title(f"Code length by author ({longer:.1%} of samples are longer and not shown)")
    axis.set_xlabel("Characters")
    axis.set_ylabel("Share of samples (density)")
    axis.legend(frameon=False)
    return _save(figure, axis, "code_length_distribution.png")


def plot_median_length(train: pd.DataFrame) -> str:
    medians = train.groupby(["origin", "kind"])["n_lines"].median().unstack()[KINDS]
    medians = medians.rename(index={"cp": "Competitive programming", "github": "GitHub"})
    figure, axis = plt.subplots(figsize=(9, 5))
    width = 0.26
    for position, kind in enumerate(KINDS):
        bars = axis.bar([x + (position - 1) * width for x in range(len(medians))],
                        medians[kind], width=width * 0.92, color=COLORS[kind],
                        label=NAMES[kind])
        axis.bar_label(bars, fmt="%.0f", padding=2)
    axis.set_xticks(range(len(medians)), medians.index)
    axis.set_title("Median code length by origin and author")
    axis.set_ylabel("Lines")
    axis.legend(frameon=False)
    return _save(figure, axis, "code_length_by_origin.png")


def plot_composition(train: pd.DataFrame) -> str:
    counts = train.groupby(["language", "kind"]).size().unstack(fill_value=0)[KINDS]
    figure, axis = plt.subplots(figsize=(9, 5))
    bottom = pd.Series(0, index=counts.index)
    for kind in KINDS:
        axis.bar(counts.index, counts[kind], bottom=bottom, color=COLORS[kind],
                 edgecolor="white", linewidth=2, label=NAMES[kind])
        bottom = bottom + counts[kind]
    axis.set_title("Training samples by language and author")
    axis.set_ylabel("Samples")
    axis.legend(frameon=False)
    return _save(figure, axis, "samples_by_language.png")


def _save(figure, axis, name: str) -> str:
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(IMAGES / name, dpi=150)
    plt.close(figure)
    return f"img/{name}"


def table(header: list[str], rows: list[list]) -> list[str]:
    def line(cells: list) -> str:
        return "| " + " | ".join(f"{cell:,}" if isinstance(cell, int) else str(cell)
                                 for cell in cells) + " |"
    return [line(header), "|" + "---|" * len(header), *map(line, rows), ""]


def count_table(frame: pd.DataFrame, column: str, title: str) -> list[str]:
    counts = frame.groupby([column, "kind"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=KINDS, fill_value=0)
    rows = [[name, *map(int, row), int(row.sum())] for name, row in counts.iterrows()]
    rows.append(["**Total**", *map(int, counts.sum()), int(counts.to_numpy().sum())])
    return table([title, *NAMES.values(), "Total"], rows)


def share(flags: pd.Series) -> str:
    return f"{flags.mean():.1%}" if len(flags) else "–"


def write_report(train: pd.DataFrame, dev: pd.DataFrame, refined: pd.DataFrame,
                 dropped: dict[str, int], baseline: dict[str, float], model: Model,
                 charts: list[str]) -> None:
    served = aucs(dev, dev["probability"].to_numpy())
    cell = train.assign(cell=train["language"] + ", " + train["origin"])
    lines = [
        "# The data", "",
        "Written by `python -m detector.describe`; do not edit by hand. Numbers come from",
        "the train and dev parts of DroidCollection. The test part is not read here.", "",
        "## The training sample", "",
        f"{len(train):,} samples after cleaning and balancing. Human and AI code are equally",
        "common in every language and origin.", "",
        *count_table(train, "language", "Language"),
        *count_table(train, "origin", "Origin"),
        "Adversarial code (AI asked to write like a human) exists almost only for GitHub:", "",
        *count_table(cell, "cell", "Language, origin"),
        f"The dev sample, built the same way, has {len(dev):,} samples.", "",
        "## Cleaning", "",
        "Counted on the whole train part, before sampling.", "",
        *table(["Step", "Samples"], [
            ["In the train part", dropped["total"]],
            ["Left out: other languages and sources, AI-refined code",
             dropped["out_of_scope"]],
            [f"Dropped: shorter than {MIN_CODE_CHARS} characters", dropped["short"]],
            ["Dropped: copies of another sample (ignoring whitespace)",
             dropped["duplicates"]],
            ["Kept", dropped["kept"]]]),
        "## Code length", "",
        *table(["Author", "Median characters", "Median lines"],
               [[NAMES[kind], int(train.loc[train["kind"] == kind, "n_chars"].median()),
                 int(train.loc[train["kind"] == kind, "n_lines"].median())]
                for kind in KINDS]),
        *[f"![]({chart})\n" for chart in charts],
        "## Can length alone tell AI from human?", "",
        "A logistic regression that sees only `n_chars` and `n_lines`, trained on train,",
        f"against the served model (`{model.version}`). AUC on dev; 0.5 is a coin toss.", "",
        *table(["Model", "All AI", "Plain AI", "Adversarial AI"],
               [["Length only", *(f"{baseline[key]:.3f}" for key in ("all", *KINDS[1:]))],
                [f"Served model `{model.version}`",
                 *(f"{served[key]:.3f}" for key in ("all", *KINDS[1:]))]]),
    ]
    if abs(baseline["all"] - 0.5) < 0.05:
        lines += ["Length alone is about as good as a coin toss, so the model's result does",
                  "not come from code size.", ""]
    lines += [
        "## AI-refined code", "",
        "`MACHINE_REFINED` is human code rewritten by AI. It is not in the training sample.",
        f"Share flagged by the served model (`{model.version}`) on dev:", "",
        *table(["Code", "Samples", "Flagged"],
               [*[[NAMES[kind], int((dev["kind"] == kind).sum()),
                   share(dev.loc[dev["kind"] == kind, "flagged"])] for kind in KINDS],
                ["**AI-refined**", len(refined), f"**{share(refined['flagged'])}**"]]),
        *table(["AI-refined, by language", "Samples", "Flagged"],
               [[language, len(group), share(group["flagged"])]
                for language, group in refined.groupby("language")]),
    ]
    (REPORTS / "data.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Compute everything and write the report with its charts."""
    IMAGES.mkdir(parents=True, exist_ok=True)
    train = with_length(data.load_droid(ROOT, data.TRAIN, PER_GROUP, SEED))
    dev = with_length(data.load_droid(ROOT, data.DEV, EVAL_PER_GROUP, SEED))
    model = Model.load()
    analyzer = Analyzer(model)
    write_report(train, score(dev, analyzer), score(load_refined(model.languages), analyzer),
                 cleaning_counts(), length_baseline(train, dev), model,
                 [plot_length_distribution(train), plot_median_length(train),
                  plot_composition(train)])
    print(f"report -> {REPORTS / 'data.md'}")


if __name__ == "__main__":
    main()
