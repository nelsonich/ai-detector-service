import json
import math
from pathlib import Path

import numpy as np
import pytest
from samples import HUMAN_JS

from detector import reasons
from detector.analyzer import Analyzer
from detector.model import DEFAULT_PATH, LinearModel, Model, Tree, TreeModel

GOLDEN = Path(__file__).parent / "golden_predictions.json"


def tree_model(trees: list[dict], baseline: float = 0.0, features=("a", "b")) -> TreeModel:
    return TreeModel(version="test", languages=("javascript",), features=tuple(features),
                     thresholds={"javascript": 0.5}, human_median=np.zeros(len(features)),
                     baseline=baseline, trees=tuple(Tree.from_json(tree) for tree in trees))


def test_linear_probability_is_the_logistic_of_scaled_features(model):
    probability = model.probability({"blank_line_ratio": 0.3, "n_identifiers": 5.0})
    assert probability == pytest.approx(1 / (1 + math.exp(-2.5)))


def test_tree_follows_thresholds_and_missing_values():
    # Root splits on a <= 1; its right child splits on b <= 5, missing b goes left.
    tree = {"feature": [0, 0, 1, 0, 0], "threshold": [1.0, 0.0, 5.0, 0.0, 0.0],
            "left": [1, 0, 3, 0, 0], "right": [2, 0, 4, 0, 0],
            "value": [0.0, -1.0, 0.0, 0.5, 2.0],
            "is_leaf": [False, True, False, True, True],
            "missing_left": [False, False, True, False, False]}
    model = tree_model([tree, tree], baseline=0.25)
    rows = np.array([[1.0, 9.0], [2.0, 5.0], [2.0, 6.0], [2.0, np.nan], [np.nan, 6.0]])
    leaves = np.array([-1.0, 0.5, 2.0, 0.5, 2.0])
    assert model.raw_scores(rows) == pytest.approx(0.25 + 2 * leaves)


def test_exported_trees_reproduce_sklearn():
    ensemble = pytest.importorskip("sklearn.ensemble")
    from detector.train import export_trees

    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 5))
    x[rng.random(x.shape) < 0.05] = np.nan
    y = (np.nan_to_num(x[:, 0]) * np.nan_to_num(x[:, 1]) + np.nan_to_num(x[:, 2]) > 0)
    classifier = ensemble.HistGradientBoostingClassifier(max_iter=40, random_state=0).fit(x, y)
    model = tree_model(export_trees(classifier), features="abcde",
                       baseline=float(np.ravel(classifier._baseline_prediction)[0]))
    assert model.probabilities(x) == pytest.approx(classifier.predict_proba(x)[:, 1], abs=1e-9)


def test_served_model_reproduces_the_golden_predictions():
    model = Model.load(DEFAULT_PATH)
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert set(golden[0]["features"]) == set(model.features)
    for sample in golden:
        assert model.probability(sample["features"]) == pytest.approx(sample["probability"],
                                                                      abs=1e-6)


def test_reasons_keep_only_features_that_push_towards_ai(model):
    values = {"blank_line_ratio": 0.3, "n_identifiers": 20.0}
    built = reasons.build(model, values, model.probability(values))
    assert [r["feature"] for r in built] == ["blank_line_ratio"]
    assert built[0]["text"] == ("Share of blank lines: 30%, higher than in typical human "
                                "code (5%)")


def test_reasons_work_for_trees():
    # One stump: a > 1 adds 3 to the log-odds, so only "a" can explain a flag.
    stump = {"feature": [0, 0, 0], "threshold": [1.0, 0.0, 0.0], "left": [1, 0, 0],
             "right": [2, 0, 0], "value": [0.0, -3.0, 3.0],
             "is_leaf": [False, True, True], "missing_left": [False, False, False]}
    model = tree_model([stump])
    values = {"a": 2.0, "b": 7.0}
    built = reasons.build(model, values, model.probability(values))
    assert [r["feature"] for r in built] == ["a"]


def test_every_extracted_feature_has_a_label():
    extracted = Analyzer.__init__.__globals__["FeatureExtractor"]().extract(HUMAN_JS, "javascript")
    assert set(extracted) == set(reasons.LABELS)


def test_load_reads_both_kinds(tmp_path, model):
    common = {"version": "v", "languages": ["javascript", "python"],
              "features": list(model.features), "human_median": [0.05, 8.0]}
    path = tmp_path / "model.json"
    path.write_text(json.dumps(common | {
        "mean": [0.1, 10.0], "scale": [0.1, 5.0], "coef": [1.0, -0.5], "intercept": 0.0,
        "threshold": 0.6}))
    linear = Model.load(path)
    values = {"blank_line_ratio": 0.3, "n_identifiers": 5.0}
    assert isinstance(linear, LinearModel)
    assert linear.thresholds == {"javascript": 0.6, "python": 0.6}
    assert linear.probability(values) == pytest.approx(model.probability(values))

    leaf = {"feature": [0], "threshold": [0.0], "left": [0], "right": [0], "value": [1.5],
            "is_leaf": [True], "missing_left": [False]}
    path.write_text(json.dumps(common | {
        "kind": "hgb", "baseline": 0.5, "trees": [leaf],
        "thresholds": {"javascript": 0.8, "python": 0.7}}))
    trees = Model.load(path)
    assert isinstance(trees, TreeModel) and trees.thresholds["python"] == 0.7
    assert trees.probability(values) == pytest.approx(1 / (1 + math.exp(-2.0)))

    path.write_text(json.dumps(common | {"language_features": ["python"], "threshold": 0.5}))
    with pytest.raises(ValueError):
        Model.load(path)


def test_analyzer_refuses_what_the_model_cannot_judge(model):
    analyzer = Analyzer(model)
    markup = analyzer.analyze("<p>hello, this is a long enough page</p>" * 3, "html")
    assert markup["unsupported_reason"] == "language" and markup["threshold"] is None
    assert analyzer.analyze("let a = 1", "javascript")["unsupported_reason"] == "too_short"
    verdict = analyzer.analyze(HUMAN_JS, "javascript")
    assert verdict["supported"] and 0 <= verdict["probability"] <= 1
    assert verdict["threshold"] == 0.6
    assert verdict["reasons"] == [] or verdict["flagged"]
