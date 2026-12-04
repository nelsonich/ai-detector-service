# Model report (Tatev)

All variants are compared on **dev**. Thresholds: one per language, chosen on dev so that
5% of human code is flagged, unless noted. Test is scored once, for the final model only,
with `python -m detector.test_run`.

Target set at the start: plain AI caught >= 22%, adversarial >= 34%, 5% of human code flagged.

## Decision

**Gradient boosting (HistGradientBoostingClassifier) on the 29 features, one threshold per
language chosen on all human dev code** (`hgb-29f-1`).

- It catches 61% of plain AI and 66% of adversarial AI on dev, against 15% and 35% for the
  logistic regression served now, with the same 5% of human code flagged in every language.
- Language columns (35 inputs) add +0.007 AUC and +2 points recall: below the agreed bar
  (+0.01 AUC or +3 points), so the model keeps 29 features.
- Thresholds chosen on competitive-programming human code only were rejected (see below).

## Comparison (dev)

`docker compose run --rm train python -m detector.compare`

| Model | Thresholds on | AUC | Plain AI | Adversarial | Human flagged | FPR ATCODER | FPR CODEFORCES | FPR LEETCODE | FPR STARCODER | FPR TACO | FPR THEVAULT |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Random baseline (DummyClassifier) | all | 0.498 | 5% | 4% | 5% | 2% | 4% | 5% | 5% | 7% | 5% |
| LR, 10 features, no adversarial | all | 0.741 | 16% | 21% | 5% | 6% | 15% | 1% | 13% | 0% | 1% |
| LR, 10 features | all | 0.773 | 9% | 22% | 5% | 4% | 30% | 0% | 12% | 0% | 0% |
| LR, 29 features, no adversarial | all | 0.771 | 22% | 26% | 5% | 6% | 10% | 2% | 13% | 0% | 2% |
| LR, 29 features (served now) | all | 0.804 | 15% | 35% | 5% | 7% | 20% | 2% | 12% | 0% | 1% |
| **HGB, 29 features (chosen)** | **all** | **0.926** | **61%** | **66%** | **5%** | **20%** | **2%** | **6%** | **12%** | **0%** | **2%** |
| HGB, 29 features | cp only | 0.926 | 71% | 72% | 11% | 29% | 2% | 7% | 32% | 1% | 3% |
| HGB, 35 inputs (29 + language) | all | 0.933 | 63% | 68% | 5% | 19% | 2% | 7% | 12% | 0% | 2% |
| HGB, 35 inputs (29 + language) | cp only | 0.933 | 74% | 77% | 11% | 28% | 2% | 7% | 31% | 1% | 3% |

### Chosen model per language (dev)

| Language | AUC | Human flagged | Plain AI | Adversarial |
|---|---|---|---|---|
| c | 0.959 | 5% | 81% | 76% |
| cpp | 0.940 | 5% | 74% | 72% |
| csharp | 0.930 | 5% | 57% | 70% |
| java | 0.917 | 5% | 57% | 65% |
| javascript | 0.849 | 5% | 35% | 46% |
| python | 0.943 | 5% | 66% | 68% |

JavaScript stays the weakest language: about a third of plain AI and under half of
adversarial AI is caught.

## Other variants tried (logistic regression, dev, one common threshold)

| Variant | AUC | Worst language (human flagged) | Plain AI | Adversarial |
|---|---|---|---|---|
| 29 features (served now) | 0.804 | 8% (javascript) | 14% | 34% |
| + log of count features | 0.793 | 8% | 13% | 30% |
| + language columns | 0.808 | 8% (c) | 15% | 36% |
| + log + language | 0.797 | 7% | 14% | 32% |
| + log + language, threshold per language | 0.797 | 5% | 15% | 32% |
| + language, threshold per language | 0.808 | 5% | 16% | 35% |

- Log transforms make the linear model worse: dropped.
- Language columns help a little; thresholds per language bring every language to 5%.
- No linear variant reaches the target for plain AI (best: 16%). One linear model cannot
  catch plain and adversarial AI at once; gradient boosting can.

## Checks

**1. Per source.** HGB beats LR inside every source, so it does not just recognise the source
(LR partly does: below chance inside Codeforces).

| Source | LR 29 AUC | HGB 29 AUC |
|---|---|---|
| ATCODER | 0.787 | 0.887 |
| CODEFORCES | 0.477 | 0.961 |
| LEETCODE | 0.706 | 0.855 |
| STARCODER | 0.648 | 0.823 |
| TACO | 0.981 | 0.990 |
| THEVAULT | 0.890 | 0.967 |

**2. Length.** Without n_chars, n_lines, max_line_length and avg_line_length (measured on the
35-input model) AUC goes from 0.933 to 0.926, plain AI from 63% to 60%, adversarial from 68%
to 64%. The model did not mostly learn length.

**3. Copies.** 58 of 28,629 test samples copy a training sample (whitespace ignored);
without them the numbers do not change.

**4. Reasons.** For 0.5% of flagged dev samples no single feature, set to its human median,
lowers the probability by 0.01 or more: almost every flag can be explained to the teacher.

## Threshold rule

Thresholds chosen on competitive-programming human code only were tested because AtCoder
human code is flagged at 20%. They make things worse: human code flagged rises to 11%
overall, AtCoder to 29% and StarCoder to 32%. HGB scores Codeforces and TACO human code very
low, so thresholds chosen on it are low and flag more of everything else. Recall rises only
because the thresholds fall. Thresholds stay chosen on all human dev code.

Risk to watch: AtCoder (20%) and StarCoder (12%) human code is flagged more often than 5%.
AtCoder has only about 100 human dev samples, so the figure is noisy, but student code can
look like AtCoder code. The check that matters is on a client's own code.

## Final model

`hgb-29f-1`: gradient boosting on the 29 features, one threshold per language chosen on all
human dev code, trained without loading test. These are the defaults:

```bash
docker compose run --rm train python -m detector.train --errors data/experiments/errors-final.jsonl
```

It writes `models/model.json` and `tests/golden_predictions.json`. Trained twice, by Tatev
and by Nelson: both runs gave the same golden file and the same thresholds.

Thresholds: c 0.6458, cpp 0.7151, csharp 0.768, java 0.7961, javascript 0.8145,
python 0.8084. The exported trees give sklearn's probabilities exactly on dev (largest gap
0.0); `tests/golden_predictions.json` holds 200 dev samples, and the service's tests check
that its loader gives the same probabilities.

Test, run once:

```bash
docker compose run --rm train python -m detector.test_run models/model.json --write
```

| Model | AUC | Human flagged | Plain AI | Adversarial |
|---|---|---|---|---|
| hgb-29f-1, dev | 0.926 | 5% (every language) | 61% | 66% |
| hgb-29f-1, test | 0.926 | 5% (worst language 5%) | 62% | 65% |

Test was scored once, on 2026-12-04, after the model and its thresholds were fixed.
The test numbers repeat the dev ones, so the thresholds chosen on dev hold on new data.

| Language (test) | AUC | Human flagged | Plain AI | Adversarial |
|---|---|---|---|---|
| c | 0.952 | 5% | 81% | 73% |
| cpp | 0.939 | 5% | 73% | 72% |
| csharp | 0.928 | 5% | 56% | 67% |
| java | 0.912 | 5% | 57% | 65% |
| javascript | 0.853 | 5% | 35% | 44% |
| python | 0.952 | 5% | 71% | 69% |

| Source (test) | AUC | Human flagged | Plain AI | Adversarial |
|---|---|---|---|---|
| ATCODER | 0.952 | 8% | 85% | - |
| CODEFORCES | 0.962 | 2% | 73% | - |
| LEETCODE | 0.855 | 7% | 55% | 55% |
| STARCODER | 0.828 | 12% | 55% | 57% |
| TACO | 0.990 | 0% | 71% | - |
| THEVAULT | 0.964 | 2% | 72% | 69% |

AtCoder human code is flagged at 8% on test against 20% on dev: with about 100 samples
the dev figure was noise, as suspected. StarCoder stays at 12% on both.

## Sona's demo set

60 samples picked by `python -m detector.demo_set` from the dev part: GitHub code of 20–60
lines in JavaScript and Python, 20 human, 20 plain AI, 20 AI asked to write like a human.
Scored through the service's own code (the same numbers as from the model file):

```bash
docker compose run --rm train python -m detector.evaluate data/demo.jsonl
```

| Model | AUC | Human flagged | Plain AI | Adversarial |
|---|---|---|---|---|
| LR, served now (lr-29f-2) | 0.686 | 20% (4 of 20) | 5% (1 of 20) | 20% (4 of 20) |
| **hgb-29f-1** | **0.849** | **15% (3 of 20)** | **60% (12 of 20)** | **45% (9 of 20)** |

| hgb-29f-1 by language | AUC | Human flagged | Plain AI | Adversarial |
|---|---|---|---|---|
| javascript | 0.835 | 10% | 40% | 40% |
| python | 0.855 | 20% | 80% | 50% |

- The new model catches far more AI on the demo set than the served one (12 of 20 plain AI
  instead of 1) and flags fewer human samples.
- Human code is flagged at 15%, not 5%. Readable mid-length GitHub code is flagged more
  often than average, as StarCoder (12%) and AtCoder (20%) showed on dev.
- With 20 samples per group the numbers are very uncertain (3 of 20 flagged is consistent
  with anything from about 3% to 38%). The demo set comes from dev, where the thresholds were
  chosen, so it shows behaviour, not an independent measurement.
- All 24 flagged samples get at least one reason from the service.

## Error review

20 flagged human and 20 missed AI dev samples, picked at random
(`data/experiments/errors-29f.jsonl`, HGB 29 features, thresholds per language).
Numbers in brackets are line numbers in that file.

**Flagged human code** (14 GitHub, 6 competitive programming; C++ 6, Java 4, C# 4,
Python 4, JavaScript 2; probability 0.72–0.96):

- Tidy, conventional code: even 4-space indents, descriptive names, standard structure.
  Plain data classes with a constructor and getters (2, 9), a Unity script (19), model
  classes (16), IDE-formatted Java (8). Well-formatted human code looks like AI code.
- Many explanatory comments: doc comments on every method (3), a comment before every step
  (7, 11), long instruction blocks (16), banner comments (5). A high comment share pushes
  towards AI.
- Very short LeetCode solutions in `class Solution` form (13, 15: 3–6 lines; also 1, 4).
  Short code carries little evidence, and AI solutions in this exact form are common.
- Long descriptive names (4: `no_of_elements`, `new_part_from_here`; 18).

**Missed AI code** (13 plain, 7 adversarial; JavaScript 8, Java 5, Python 3, C++ 2, C# 2;
probability 0.04–0.81):

- Short textbook solutions to competitive problems (24 binary search, 28, 32, 36): the
  shortest correct solution looks the same whoever writes it (probability 0.13–0.33).
- Boilerplate whose shape is set by a framework: `setup.py` (29), a React entry file (21),
  getters and setters (23), a `module.exports` config (34), a Jest test file (40).
- Adversarial code with human habits: tab indentation (37, probability 0.04), `var` and
  unused variables (22), awkward comments ("It's purpose", 30), a missing final brace (25, 39).
- Unfinished stubs with placeholder comments (33 "write code here", 40).
- JavaScript is 8 of the 20, in line with its low recall (35% plain, 46% adversarial).

**What this means for the service**

- The false flags that matter most are careful students: tidy, well-commented code and
  very short solutions. The teacher's text should say this plainly, and very short code
  might deserve a weaker wording or no verdict.
- Short standard solutions and framework boilerplate cannot be told apart by style; no
  feature change will fix that.

**Data notes (for data.py)**

- Human C++ code from GitHub has the contents of angle brackets removed
  (3, 10, 20: `#include ` with nothing after it, `vector     Fields;`).
- 12 of the 13 missed plain-AI samples end with a newline; none of the 20 flagged human and
  none of the 7 adversarial samples do. The features barely see this (lines are split with
  `splitlines`), but it should be checked across the dataset before a feature picks it up.

Both checked on the whole dev sample (Nelson):

| | Human | Plain AI | Adversarial |
|---|---|---|---|
| GitHub code ending with a newline | 0% | 91% | 0% |
| Competitive code ending with a newline | 42% | 86% | 0% |
| GitHub C and C++ with an empty `#include` | 15% | 0% | 0% |

The trailing newline would give plain AI away almost perfectly, and the features do not use
it. The removed angle brackets do reach the features (names, line lengths), so the C and
C++ results may flatter the model.
