import json
import math

import pytest
from samples import HUMAN_JS

from detector import reasons
from detector.analyzer import Analyzer
from detector.model import Model


def test_score_is_the_logistic_of_scaled_features(model):
    probability, shares = model.score({"blank_line_ratio": 0.3, "n_identifiers": 5.0})
    assert shares == pytest.approx({"blank_line_ratio": 2.0, "n_identifiers": 0.5})
    assert probability == pytest.approx(1 / (1 + math.exp(-2.5)))


def test_reasons_keep_only_features_that_push_towards_ai(model):
    values = {"blank_line_ratio": 0.3, "n_identifiers": 20.0}
    _, shares = model.score(values)
    built = reasons.build(model, values, shares)
    assert [r["feature"] for r in built] == ["blank_line_ratio"]
    assert built[0]["text"] == ("Share of blank lines: 30%, higher than in typical human "
                                "code (5%)")


def test_every_extracted_feature_has_a_label():
    extracted = Analyzer.__init__.__globals__["FeatureExtractor"]().extract(HUMAN_JS, "javascript")
    assert set(extracted) == set(reasons.LABELS)


def test_load_reads_what_training_writes(tmp_path, model):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({
        "version": model.version, "languages": model.languages, "features": model.features,
        "mean": model.mean, "scale": model.scale, "coef": model.coef,
        "intercept": model.intercept, "threshold": model.threshold,
        "human_median": model.human_median, "test_metrics": {}}))
    assert Model.load(path) == model


def test_analyzer_refuses_what_the_model_cannot_judge(model):
    analyzer = Analyzer(model)
    assert analyzer.analyze("<p>hello, this is a long enough page</p>" * 3,
                            "html")["unsupported_reason"] == "language"
    assert analyzer.analyze("let a = 1", "javascript")["unsupported_reason"] == "too_short"
    verdict = analyzer.analyze(HUMAN_JS, "javascript")
    assert verdict["supported"] and 0 <= verdict["probability"] <= 1
    assert verdict["reasons"] == [] or verdict["flagged"]
