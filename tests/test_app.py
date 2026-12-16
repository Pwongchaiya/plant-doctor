"""Checks that only an uncertain result sends the user to the extension office."""
import sys

sys.path.insert(0, ".")
from app import describe
from config import CLASSES


def _result(abstain):
    """Take the abstain flag. Return the PipelineResult keys that describe reads."""
    return {
        "usable_leaf": True,
        "label": CLASSES[1],
        "confidence": 0.8,
        "abstain": abstain,
        "cnn_label": CLASSES[1],
        "nlp_label": None,
        "tips": "Water the soil.",
    }


def test_referral():
    uncertain, confident = describe(_result(True)), describe(_result(False))
    assert "Uncertain" in uncertain and "extension office" in uncertain
    assert "Early blight (80% confidence)" in confident and "extension office" not in confident
