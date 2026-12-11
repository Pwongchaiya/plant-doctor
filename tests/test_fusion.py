"""Checks fusion with the placeholder settings: agree, conflict, no text and low confidence."""
import sys

import numpy as np
import pytest

sys.path.insert(0, "src")
import fusion
from config import CLASSES

NO_TEXT = np.full(10, 0.1, "float32")


def _vector(index, top):
    """Take a class index and its probability. Return a (10,) float32 vector that sums to 1."""
    p = np.full(10, (1 - top) / 9, "float32")
    p[index] = top
    return p


@pytest.fixture(autouse=True)
def _placeholders(monkeypatch):
    """Use the placeholders, so that tuning models/fusion.json does not break these tests."""
    monkeypatch.setattr(fusion, "load_settings", lambda: fusion.PLACEHOLDERS)


def test_agree():
    r = fusion.fuse(_vector(1, 0.82), _vector(1, 0.64), True)
    assert r["label"] == r["cnn_label"] == r["nlp_label"] == CLASSES[1]
    assert abs(r["confidence"] - 0.766) < 1e-3
    assert r["abstain"] is False and r["conflict"] is False
    assert r["probs"].dtype == np.float32


def test_conflict():
    r = fusion.fuse(_vector(1, 0.82), _vector(3, 0.64), True)
    assert abs(r["confidence"] - 0.586) < 1e-3
    assert r["abstain"] is True and r["conflict"] is True


def test_no_text():
    r = fusion.fuse(_vector(1, 0.82), NO_TEXT, False)
    assert abs(r["confidence"] - 0.82) < 1e-3 and r["nlp_label"] is None
    assert r["abstain"] is False and r["conflict"] is False


def test_low_confidence():
    r = fusion.fuse(_vector(1, 0.5), NO_TEXT, False)
    assert r["abstain"] is True and r["conflict"] is False
