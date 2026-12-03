"""Feature extraction, copied from the research repository (commit 90d0711).

Training and serving both import from here, so the model always sees the same numbers.
"""

from detector.features.extractor import FeatureExtractor

__all__ = ["FeatureExtractor"]
