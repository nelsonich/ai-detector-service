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
  "probability": 0.89,
  "flagged": true,
  "threshold": 0.81,
  "reasons": [
    {"feature": "blank_line_ratio", "value": 0.21, "typical_human": 0.08,
     "text": "Share of blank lines: 21%, higher than in typical human code (8%)"}
  ],
  "model_version": "hgb-29f-1"
}
```

- `flagged` is true when `probability` reaches `threshold`. Every language has its own
  threshold, set so that about 5% of human code in that language is flagged.
- `reasons` (at most three) are filled only for flagged code. A reason is a feature that,
  replaced by its typical human value, lowers the probability by 0.01 or more.
- `supported: false` means no verdict: the model does not cover the language (HTML and CSS
  included; `threshold` is then null) or the code is shorter than 50 characters.

`GET /health` returns the loaded model, its languages and the threshold of each.

## How it works

```
code -> prepare.py -> features/ -> model.py -> reasons.py -> answer
```

| File | What it does |
|---|---|
| `src/detector/prepare.py` | Normalises code the same way in training and in the service |
| `src/detector/features/` | Numeric features of code (layout, comments, structure, names) |
| `src/detector/data.py` | Loads and cleans training data, makes the train/val/test split |
| `src/detector/train.py` | Trains the model, picks the thresholds on dev, writes the model file |
| `src/detector/compare.py` | Compares model variants on dev in one table |
| `src/detector/test_run.py` | Scores a model file on the test part, once, at the end |
| `src/detector/model.py` | Loads the model (plain JSON: logistic regression or boosted trees) and scores features |
| `src/detector/reasons.py` | Finds the features behind a flag and words them for the teacher |
| `src/detector/analyzer.py` | Ties the steps together |
| `src/detector/api.py` | The HTTP API |
| `src/detector/evaluate.py` | Scores a local file of labelled samples |
| `src/detector/describe.py` | Writes `reports/data.md`: the sample, cleaning, code length, a length-only baseline |
| `src/detector/demo_set.py` | Picks 60 dev samples into `data/demo.jsonl` for the demo |
| `src/detector/static/demo.html` | The try-it-by-hand page |

The model is a JSON file with the trees as plain lists, so the service needs neither
scikit-learn nor pickle. `tests/golden_predictions.json` holds 200 dev samples with
scikit-learn's probabilities, and the tests check that the service gives the same ones.
Features come from one module for training and serving, and `tests/test_features.py` checks
them against values computed by the research code.

## Training

The model is trained on DroidCollection only, a public dataset of human and AI code. Part of
its AI code is *adversarial*: the AI was told to write so that the code looks human-written.

```bash
docker compose run --rm download     # 650 MB into data/droid/, once
docker compose run --rm train        # about 3 minutes
```

`train` fits on the dataset's train part and picks one threshold per language on dev. It
does not load the test part. By default it trains the served model, gradient boosting on the
29 features, and writes `models/model.json` (`"kind": "hgb"`, dev numbers inside) and
`tests/golden_predictions.json`. Options for experiments: `--classifier lr` for the logistic
regression, `--language-feature`, `--no-per-language-threshold`, `--log-counts`,
`--drop-features` (`size` = the four length features), `--no-adversarial`,
`--chart-features`, `--errors FILE` (flagged human and missed AI dev samples to read),
`--out` (use `data/experiments/`). A model with log features or language columns is an
experiment: the service refuses to load it.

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

Trained on 152,752 samples (76,365 human, 45,561 plain AI, 30,826 adversarial). Models
were compared on the dev part, with 5% of human code flagged in every language. The test
part (14,310 human, 8,231 plain AI, 6,088 adversarial samples) was scored once, for the
final model.

| Model | Part | AUC | AI caught: plain | AI caught: adversarial |
|---|---|---|---|---|
| Code length only (`n_chars`, `n_lines`) | dev | 0.48 | – | – |
| Logistic regression, 10 features | dev | 0.77 | 9% | 22% |
| Logistic regression, 29 features | dev | 0.80 | 15% | 35% |
| Gradient boosting, 29 features (`hgb-29f-1`) | dev | 0.93 | 61% | 66% |
| **Gradient boosting, 29 features (served, `hgb-29f-1`)** | **test** | **0.93** | **62%** | **65%** |

- On test 5.0% of human code is flagged, between 4.5% and 5.5% by language: the
  thresholds chosen on dev hold.
- One linear model cannot catch plain and adversarial AI at once; gradient boosting can.
- JavaScript is the weakest language: on test AUC 0.85, 35% of plain and 44% of adversarial
  AI caught.
- Human code from StarCoder (12%) and AtCoder (8%) is flagged more often than 5%.
- In the dataset, human C and C++ code from GitHub has the contents of angle brackets
  removed (15% of samples have an empty `#include`), so the C and C++ numbers may flatter
  the model.
- The numbers describe code like DroidCollection's. How the model behaves on a client's own
  code has to be measured on that code.

Details: `reports/model.md` (model) and `reports/data.md` (data).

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
