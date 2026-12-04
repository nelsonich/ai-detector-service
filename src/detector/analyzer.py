"""One code sample in, one verdict out. Used by the API and by offline evaluation."""

from detector import reasons
from detector.features import FeatureExtractor
from detector.model import Model
from detector.prepare import MIN_CODE_CHARS, prepare

UNSUPPORTED_LANGUAGE = "language"
TOO_SHORT = "too_short"


class Analyzer:
    """Prepare the code exactly as in training, extract features and score them."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.extractor = FeatureExtractor()

    def analyze(self, code: str, language: str) -> dict:
        """Return the verdict; ``supported`` is false when the model cannot judge the code."""
        threshold = self.model.thresholds.get(language)
        base = {"model_version": self.model.version, "threshold": threshold}
        if threshold is None:
            return base | _unsupported(UNSUPPORTED_LANGUAGE)
        code = prepare(code, language)
        if len(code.strip()) < MIN_CODE_CHARS:
            return base | _unsupported(TOO_SHORT)
        values = self.extractor.extract(code, language)
        probability = self.model.probability(values)
        flagged = probability >= threshold
        return base | {
            "supported": True,
            "unsupported_reason": None,
            "probability": round(probability, 4),
            "flagged": flagged,
            "reasons": reasons.build(self.model, values, probability) if flagged else [],
        }


def _unsupported(why: str) -> dict:
    return {"supported": False, "unsupported_reason": why, "probability": None,
            "flagged": False, "reasons": []}
