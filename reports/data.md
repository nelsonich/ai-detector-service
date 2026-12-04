# The data

Written by `python -m detector.describe`; do not edit by hand. Numbers come from
the train and dev parts of DroidCollection. The test part is not read here.

## The training sample

152,752 samples after cleaning and balancing. Human and AI code are equally
common in every language and origin.

| Language | Human | AI, plain | AI, adversarial | Total |
|---|---|---|---|---|
| c | 8,107 | 3,066 | 5,041 | 16,214 |
| cpp | 15,464 | 10,000 | 5,464 | 30,928 |
| csharp | 11,141 | 6,153 | 5,009 | 22,303 |
| java | 15,036 | 10,000 | 5,036 | 30,072 |
| javascript | 11,346 | 6,342 | 5,005 | 22,693 |
| python | 15,271 | 10,000 | 5,271 | 30,542 |
| **Total** | 76,365 | 45,561 | 30,826 | 152,752 |

| Origin | Human | AI, plain | AI, adversarial | Total |
|---|---|---|---|---|
| cp | 18,464 | 17,660 | 826 | 36,950 |
| github | 57,901 | 27,901 | 30,000 | 115,802 |
| **Total** | 76,365 | 45,561 | 30,826 | 152,752 |

Adversarial code (AI asked to write like a human) exists almost only for GitHub:

| Language, origin | Human | AI, plain | AI, adversarial | Total |
|---|---|---|---|---|
| c, cp | 206 | 165 | 41 | 412 |
| c, github | 7,901 | 2,901 | 5,000 | 15,802 |
| cpp, cp | 5,464 | 5,000 | 464 | 10,928 |
| cpp, github | 10,000 | 5,000 | 5,000 | 20,000 |
| csharp, cp | 1,141 | 1,153 | 9 | 2,303 |
| csharp, github | 10,000 | 5,000 | 5,000 | 20,000 |
| java, cp | 5,036 | 5,000 | 36 | 10,072 |
| java, github | 10,000 | 5,000 | 5,000 | 20,000 |
| javascript, cp | 1,346 | 1,342 | 5 | 2,693 |
| javascript, github | 10,000 | 5,000 | 5,000 | 20,000 |
| python, cp | 5,271 | 5,000 | 271 | 10,542 |
| python, github | 10,000 | 5,000 | 5,000 | 20,000 |
| **Total** | 76,365 | 45,561 | 30,826 | 152,752 |

The dev sample, built the same way, has 28,591 samples.

## Cleaning

Counted on the whole train part, before sampling.

| Step | Samples |
|---|---|
| In the train part | 846,598 |
| Left out: other languages and sources, AI-refined code | 244,940 |
| Dropped: shorter than 50 characters | 367 |
| Dropped: copies of another sample (ignoring whitespace) | 790 |
| Kept | 600,501 |

## Code length

| Author | Median characters | Median lines |
|---|---|---|
| Human | 791 | 27 |
| AI, plain | 856 | 30 |
| AI, adversarial | 1,017 | 35 |

![](img/code_length_distribution.png)

![](img/code_length_by_origin.png)

![](img/samples_by_language.png)

## Can length alone tell AI from human?

A logistic regression that sees only `n_chars` and `n_lines`, trained on train,
against the served model (`hgb-29f-1`). AUC on dev; 0.5 is a coin toss.

| Model | All AI | Plain AI | Adversarial AI |
|---|---|---|---|
| Length only | 0.476 | 0.504 | 0.438 |
| Served model `hgb-29f-1` | 0.926 | 0.925 | 0.927 |

Length alone is about as good as a coin toss, so the model's result does
not come from code size.

## AI-refined code

`MACHINE_REFINED` is human code rewritten by AI. It is not in the training sample.
Share flagged by the served model (`hgb-29f-1`) on dev:

| Code | Samples | Flagged |
|---|---|---|
| Human | 14,284 | 5.0% |
| AI, plain | 8,204 | 60.7% |
| AI, adversarial | 6,103 | 66.3% |
| **AI-refined** | 12,466 | **60.6%** |

| AI-refined, by language | Samples | Flagged |
|---|---|---|
| c | 573 | 76.6% |
| cpp | 851 | 71.9% |
| csharp | 1,604 | 62.8% |
| java | 3,785 | 56.8% |
| javascript | 1,063 | 30.1% |
| python | 4,590 | 66.1% |
