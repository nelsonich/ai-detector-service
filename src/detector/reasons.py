"""Human-readable reasons behind a flag: the features that pushed the score towards AI."""

import numpy as np

from detector.model import Model

MAX_REASONS = 3
# A feature is a reason when the typical human value in its place lowers the probability
# by at least this much.
MIN_DROP = 0.01
# Feature -> (what the teacher reads, how the number is shown).
LABELS = {
    "blank_line_ratio": ("Share of blank lines", "percent"),
    "tab_indent_ratio": ("Share of lines indented with tabs", "percent"),
    "even_indent_ratio": ("Share of lines with an even indent", "percent"),
    "comment_char_ratio": ("Share of the text that is comments", "percent"),
    "avg_cyclomatic_complexity": ("Branches per function", "number"),
    "avg_nesting_depth": ("Average nesting depth", "number"),
    "avg_function_lines": ("Lines per function", "number"),
    "decisions_per_statement": ("Conditions per statement", "number"),
    "legacy_constructs_per_line": ("Old-style constructs per line", "number"),
    "n_identifiers": ("Number of distinct names", "number"),
    "n_chars": ("Length in characters", "number"),
    "n_lines": ("Number of lines", "number"),
    "avg_line_length": ("Average line length", "number"),
    "max_line_length": ("Longest line", "number"),
    "trailing_whitespace_ratio": ("Share of lines with trailing spaces", "percent"),
    "avg_indent": ("Average indent", "number"),
    "indent_std": ("Spread of indents", "number"),
    "mixed_indentation": ("Tabs and spaces mixed (1 = yes)", "number"),
    "has_comments": ("Has comments (1 = yes)", "number"),
    "comment_line_ratio": ("Share of lines with comments", "percent"),
    "max_nesting_depth": ("Deepest nesting", "number"),
    "max_cyclomatic_complexity": ("Most branches in one function", "number"),
    "statements_per_line": ("Statements per line", "number"),
    "avg_identifier_length": ("Average name length", "number"),
    "short_identifier_ratio": ("Share of names of one or two characters", "percent"),
    "snake_case_ratio": ("Share of snake_case names", "percent"),
    "camel_case_ratio": ("Share of camelCase names", "percent"),
    "token_diversity": ("Variety of tokens", "number"),
    "modern_constructs_per_line": ("Modern constructs per line", "number"),
}


def _show(value: float, kind: str) -> str:
    return f"{value:.0%}" if kind == "percent" else f"{value:.2f}".rstrip("0").rstrip(".")


def drops(model: Model, values: dict[str, float], probability: float) -> dict[str, float]:
    """How much the probability falls when one feature takes its typical human value.

    Works for any model: it only asks the model for probabilities. A feature already at
    the typical value is left out: it would explain nothing.
    """
    x = model.vector(values)
    differs = np.flatnonzero(x != model.human_median)
    rows = np.repeat(x[None, :], len(differs), axis=0)
    rows[np.arange(len(differs)), differs] = model.human_median[differs]
    fall = probability - model.probabilities(rows) if len(differs) else []
    return {model.features[i]: float(drop) for i, drop in zip(differs, fall)}


def build(model: Model, values: dict[str, float], probability: float) -> list[dict]:
    """Return up to ``MAX_REASONS`` features that pushed the probability up the most."""
    fall = drops(model, values, probability)
    ranked = sorted((name for name in fall if fall[name] >= MIN_DROP),
                    key=fall.get, reverse=True)[:MAX_REASONS]
    medians = dict(zip(model.features, model.human_median.tolist()))
    reasons = []
    for name in ranked:
        label, kind = LABELS.get(name, (name, "number"))
        value, typical = values[name], medians[name]
        side = "higher" if value > typical else "lower"
        reasons.append({
            "feature": name,
            "value": value,
            "typical_human": typical,
            "text": f"{label}: {_show(value, kind)}, {side} than in typical human code "
                    f"({_show(typical, kind)})",
        })
    return reasons
