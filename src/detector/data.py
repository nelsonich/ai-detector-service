"""Training data: balanced, cleaned samples of DroidCollection's train, dev and test parts.

Dataset: https://huggingface.co/datasets/project-droid/DroidCollection (Orel et al., 2025);
``scripts/download_data.sh`` fetches it. Every language has human code from two populations
(competitive programming and GitHub), each paired with AI code for the same kind of task.
"""

import re
from pathlib import Path

import pandas as pd

from detector.prepare import MIN_CODE_CHARS, prepare

LANGUAGES = {"C": "c", "C++": "cpp", "C#": "csharp", "Java": "java",
             "JavaScript": "javascript", "Python": "python"}
HUMAN, AI, ADVERSARIAL = "human", "ai", "adversarial"
# Adversarial: AI code written under a prompt that asks it to look human-written.
KINDS = {"HUMAN_GENERATED": HUMAN, "MACHINE_GENERATED": AI,
         "MACHINE_GENERATED_ADVERSARIAL": ADVERSARIAL}
COMPETITIVE = {"ATCODER", "CODEFORCES", "LEETCODE", "TACO"}
GITHUB_PREFIXES = ("STARCODER_DATA", "THEVAULT")
TRAIN, DEV, TEST = "train", "dev", "test"
_WHITESPACE = re.compile(r"\s+")


def _origin(source: str) -> str | None:
    if source in COMPETITIVE:
        return "cp"
    if source.startswith(GITHUB_PREFIXES):
        return "github"
    return None


def _source(source: str) -> str | None:
    """Dataset source, with GitHub collections merged (``STARCODER_DATA_*`` -> ``STARCODER``)."""
    if source in COMPETITIVE:
        return source
    for prefix in GITHUB_PREFIXES:
        if source.startswith(prefix):
            return prefix.split("_")[0]
    return None


def load_droid(root: Path, part: str, per_group: int, seed: int = 42,
               adversarial: bool = True) -> pd.DataFrame:
    """Return a sample of one part with columns code, language, origin, source, kind.

    Per language and origin: up to ``per_group`` plain AI samples, up to ``per_group``
    adversarial ones, and as many human samples as both together. Human and AI code are
    thus equally common in every language and origin, so neither can stand in for the
    author. Adversarial code exists almost only for GitHub.
    """
    paths = sorted(Path(root).glob(f"{part}-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no {part} files in {root}; run scripts/download_data.sh")
    # Each file is thinned before the next is read, so the whole part never sits in memory.
    frame = pd.concat([_read(path, 3 * per_group, seed) for path in paths], ignore_index=True)
    if not adversarial:
        frame = frame[frame["kind"] != ADVERSARIAL]
    frame = clean(frame).sample(frac=1, random_state=seed)

    cell = ["language", "origin"]
    counts = frame.groupby([*cell, "kind"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[HUMAN, AI, ADVERSARIAL], fill_value=0)
    caps = counts[[AI, ADVERSARIAL]].clip(upper=per_group)
    caps[HUMAN] = caps.sum(axis=1)
    limit = [caps.at[(language, origin), kind] for language, origin, kind
             in zip(frame["language"], frame["origin"], frame["kind"])]
    rank = frame.groupby([*cell, "kind"]).cumcount()
    return frame[rank < limit].reset_index(drop=True)


def _read(path: Path, keep: int, seed: int) -> pd.DataFrame:
    """Read one file and keep at most ``keep`` random rows per language, origin and kind."""
    frame = pd.read_parquet(path, columns=["Code", "Source", "Language", "Label"])
    frame = pd.DataFrame({"code": frame["Code"], "language": frame["Language"].map(LANGUAGES),
                          "origin": frame["Source"].map(_origin),
                          "source": frame["Source"].map(_source),
                          "kind": frame["Label"].map(KINDS)})
    frame = frame.dropna(subset=["language", "origin", "kind"]).sample(frac=1, random_state=seed)
    return frame[frame.groupby(["language", "origin", "kind"]).cumcount() < keep]


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise the code, then drop short samples and copies (ignoring whitespace)."""
    out = frame.copy()
    out["code"] = [prepare(code, language)
                   for code, language in zip(out["code"].fillna(""), out["language"])]
    out = out[out["code"].str.strip().str.len() >= MIN_CODE_CHARS]
    return out[~out["code"].map(lambda code: _WHITESPACE.sub("", code)).duplicated()]
