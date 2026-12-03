import pytest

from detector.model import Model


@pytest.fixture
def model() -> Model:
    return Model(version="test", languages=("javascript",),
                 features=("blank_line_ratio", "n_identifiers"),
                 mean=(0.1, 10.0), scale=(0.1, 5.0), coef=(1.0, -0.5), intercept=0.0,
                 threshold=0.6, human_median=(0.05, 8.0))
