import numpy as np
import pytest

from detector.model import LinearModel


@pytest.fixture
def model() -> LinearModel:
    return LinearModel(version="test", languages=("javascript",),
                       features=("blank_line_ratio", "n_identifiers"),
                       thresholds={"javascript": 0.6}, human_median=np.array([0.05, 8.0]),
                       mean=np.array([0.1, 10.0]), scale=np.array([0.1, 5.0]),
                       coef=np.array([1.0, -0.5]), intercept=0.0)
