# Model report (Tatev)

All variants are compared on **dev**; test is reported only for the final model and the
served baseline. Threshold: at most 5% of human dev code flagged.
Target: plain AI caught >= 22%, adversarial >= 34%.

## Runs

```bash
docker compose run --rm train python -m detector.train --out data/experiments/base.json
docker compose run --rm train python -m detector.train --log-counts --out data/experiments/log.json
docker compose run --rm train python -m detector.train --language-feature --out data/experiments/lang.json
docker compose run --rm train python -m detector.train --log-counts --language-feature --out data/experiments/log-lang.json
docker compose run --rm train python -m detector.train --classifier hgb --out data/experiments/hgb.json
docker compose run --rm train python -m detector.train --classifier hgb --language-feature --out data/experiments/hgb-lang.json
# best LR variant + one threshold per language, and the error review samples:
docker compose run --rm train python -m detector.train --log-counts --language-feature \
    --per-language-threshold --errors data/experiments/errors.jsonl --out data/experiments/final.json
```

Each run prints two table rows (dev, test) to paste below.

## Comparison

| Variant | Part | AUC | Human flagged | Worst language | Plain AI | Adversarial |
|---|---|---|---|---|---|---|
| served (lr-29f-2) | test | 0.805 | 5% | 9% (javascript) | 14% | 34% |
| ... | dev | | | | | |

"Worst language" is the highest share of human code flagged in any one language.

## Gradient boosting

Clear win or not (told Nelson at: ...). If it wins, the service needs a new loader in
`model.py`; until then `--classifier hgb` writes metrics only.

## Threshold per language

| Language | Common threshold: human flagged | Own threshold | Human flagged | Plain AI | Adversarial |
|---|---|---|---|---|---|

## Sona's demo set

```bash
docker compose run --rm train python -m detector.evaluate data/demo.jsonl
```

| Group | n | Flagged | AUC |
|---|---|---|---|

## Error review

From `data/experiments/errors.jsonl` (20 flagged human, 20 missed AI; dev, random).

- Flagged human code shares: ...
- Missed AI code shares: ...
