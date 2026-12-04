# AI code detector service

A small HTTP service for learning platforms. A client sends a student's code, the service
answers how likely the code was written by AI and why. The teacher sees the answer next to
the submission and decides whether to talk to the student. The answer is a hint, not proof.

The service stores nothing: a request is scored and forgotten. No database, no request logs.

Built by TeamX (Group 2) for the ACA Hackathon 2026.

## Run it

Everything runs in Docker; nothing is installed on your machine.

```bash
docker compose up --build api        # the service on http://localhost:8000
docker compose run --rm test         # tests and linter
docker compose run --rm train        # retrain, rewrites models/model.json
```

Open http://localhost:8000 for a form to try it by hand, or http://localhost:8000/docs for
the API description. After `train`, rebuild `api` to serve the new model. After changing
`pyproject.toml`, add `--build` to the `run` commands.

Settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `models/model.json` | Which model to serve |
| `API_KEY` | not set | When set, requests must carry it in the `X-API-Key` header |

## API

`POST /v1/analyze`

```json
{
  "language": "javascript",
  "code": "let a = prompt('number') ...",
  "task_id": "lesson:42",
  "task_text": "Sum the even numbers below N"
}
```

Only `language` and `code` are required. `task_id` and `task_text` are accepted but not used
by the current model, so clients need not change when a later model starts using the task.

```json
{
  "supported": true,
  "unsupported_reason": null,
  "probability": 0.81,
  "flagged": true,
  "threshold": 0.80,
  "reasons": [
    {"feature": "blank_line_ratio", "value": 0.21, "typical_human": 0.08,
     "text": "Share of blank lines: 21%, higher than in typical human code (8%)"}
  ],
  "model_version": "lr-29f-2"
}
```

- `flagged` is true when `probability` reaches `threshold`. The threshold is set so that about
  5% of human code is flagged.
- `reasons` (at most three) are filled only for flagged code.
- `supported: false` means no verdict: the model does not cover the language (HTML and CSS
  included) or the code is shorter than 50 characters.

`GET /health` returns the loaded model, its languages and threshold.

## How it works

```
code -> prepare.py -> features/ -> model.py -> reasons.py -> answer
```

| File | What it does |
|---|---|
| `src/detector/prepare.py` | Normalises code the same way in training and in the service |
| `src/detector/features/` | Numeric features of code (layout, comments, structure, names) |
| `src/detector/data.py` | Loads and cleans training data, makes the train/val/test split |
| `src/detector/train.py` | Trains the logistic regression, picks the threshold, writes the model |
| `src/detector/model.py` | Loads the model (plain JSON) and scores features |
| `src/detector/reasons.py` | Turns the model's arithmetic into sentences for the teacher |
| `src/detector/analyzer.py` | Ties the steps together |
| `src/detector/api.py` | The HTTP API |
| `src/detector/evaluate.py` | Scores a local file of labelled samples |
| `src/detector/describe.py` | Writes `reports/data.md`: the sample, cleaning, code length, a length-only baseline |
| `src/detector/demo_set.py` | Picks 60 dev samples into `data/demo.jsonl` for the demo |
| `src/detector/static/demo.html` | The try-it-by-hand page |

The model is a JSON file with coefficients, so the service needs neither scikit-learn nor
pickle. Features come from one module for training and serving, and
`tests/test_features.py` checks them against values computed by the research code.

## Training

The model is trained on DroidCollection only, a public dataset of human and AI code. Part of
its AI code is *adversarial*: the AI was told to write so that the code looks human-written.

```bash
docker compose run --rm download     # 650 MB into data/droid/, once
docker compose run --rm train        # about 3 minutes
```

`train` fits on the dataset's train part, picks the thresholds on dev and reports on dev and
test. By default it trains gradient boosting with one 0/1 column per language and one
threshold per language, writes `models/model.json` (`"kind": "hgb"`, the trees as plain lists,
dev and test numbers inside) and `tests/golden_predictions.json` (200 dev samples with
sklearn's probabilities, which the service must reproduce). Options: `--classifier lr` for the
logistic regression, `--no-language-feature`, `--no-per-language-threshold`, `--log-counts`
(long-tailed counts as log(1 + x)), `--drop-features` (`size` = the four length features),
`--no-adversarial`, `--chart-features`, `--errors FILE` (flagged human and missed AI dev
samples to read), `--out` (use `data/experiments/` for comparisons). Every run also prints dev
results per source and language, and test results without test samples that copy a training
sample. Compare variants on dev; pass `--skip-test` so training never sees test
(`test_metrics` stays null).

```bash
docker compose run --rm train python -m detector.compare            # all variants, one dev table
docker compose run --rm train python -m detector.test_run FILE --write   # test, once, at the end
```

`detector.compare` trains the random baseline, logistic regression (10 and 29 features, with
and without adversarial code) and gradient boosting (29 and 35 inputs) and prints AUC, recall
and human code flagged per source on dev. `detector.test_run` scores any model file on the
test part with its own thresholds and prints the same report as training.

To score any labelled file of your own with the served model (one JSON object per line:
`language`, `code`, `label` as `human` or `ai`, optional `group`):

```bash
docker compose run --rm train python -m detector.evaluate data/my_samples.jsonl
```

## Results so far

Trained on 152,752 samples (76,365 human, 45,561 plain AI, 30,826 adversarial). Test part:
14,310 human, 8,231 plain AI and 6,088 adversarial samples. The threshold lets about 5% of
human code be flagged.

| Model | AUC | AI caught: plain | AI caught: adversarial |
|---|---|---|---|
| 10 features, trained without adversarial | 0.74 | 16% | 20% |
| 10 features, trained with adversarial | 0.78 | 8% | 21% |
| 29 features, trained without adversarial | 0.77 | 22% | 24% |
| **29 features, trained with adversarial (served)** | **0.80** | **14%** | **34%** |

- Training on adversarial code helps against it (24% to 34%) and costs on plain AI (22% to
  14%): one linear model cannot do both well. Overall it catches the same share, 22%.
- JavaScript is the weakest language for the served model: AUC 0.71, 9% of human code
  flagged, 12% of plain and 32% of adversarial AI caught.
- Adversarial code exists almost only for GitHub-style code, not for competitive programming.
- The numbers describe code like DroidCollection's. How the model behaves on a client's own
  code has to be measured on that code.

## Who does what

| Person | Area | First tasks |
|---|---|---|
| Nelson | Service and API | API contract, API key, Docker, deployment, connecting the first client. |
| Sona | Data | `data.py`: what goes into the sample, cleaning, the adversarial part; the data report (`reports/data.md`); a demo set picked from the dev part. |
| Tatev | Model | `train.py`: catch plain and adversarial AI at once (non-linear model, feature transforms), the threshold, per-language results, wording of `reasons.py`. |
| Vazgen | Design | The teacher's screen: probability, reasons, the "no verdict" states, wording that reads as a hint. Restyle `demo.html` for the live demo. |

Sona and Tatev can swap.

## Rules for data

- Datasets never go to git: `data/` is ignored.
- Real student code is not used in this project: not for training, not in tests, not in demos.
- Secrets go to `.env`, which is ignored by git and by Docker.
