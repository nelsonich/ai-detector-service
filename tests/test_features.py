import json
from pathlib import Path

import pytest
from samples import GOLDEN

from detector.features import FeatureExtractor

# Computed by the research repository (commit 90d0711) on the same code.
EXPECTED = json.loads((Path(__file__).parent / "golden_features.json").read_text())


@pytest.mark.parametrize("name", GOLDEN)
def test_features_match_the_research_repository(name):
    code, language = GOLDEN[name]
    assert FeatureExtractor().extract(code, language) == pytest.approx(EXPECTED[name])
