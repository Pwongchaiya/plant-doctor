"""Checks which keys, tips and files pipeline.run gives in each case, with mock models."""
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, "src")
import fusion
import mocks
import pipeline
from care_tips import GENERAL, TIPS
from config import CLASSES, HEALTHY_IDX

IMG = np.zeros((30, 22, 3), np.uint8)


@pytest.fixture(autouse=True)
def _mock_models(monkeypatch):
    """Replace the four models with mocks, and use the placeholder fusion settings."""
    for name in ("ae_model", "cnn_model", "nlp_model", "gan_model"):
        monkeypatch.setattr(pipeline, name, mocks)
    monkeypatch.setattr(fusion, "load_settings", lambda: fusion.PLACEHOLDERS)


def _run(monkeypatch, index, top, save=False):
    """Run the pipeline without text on a CNN vector whose highest value is top at index."""
    p = np.full(10, (1 - top) / 9, "float32")
    p[index] = top
    monkeypatch.setattr(mocks, "predict_image", lambda img: p)
    return pipeline.run(IMG, "  ", save=save)


def test_tips_cover_every_class():
    assert list(TIPS) == CLASSES


def test_rejected_photo_stops(monkeypatch):
    monkeypatch.setattr(mocks, "check_leaf", lambda img: (False, 0.2))
    assert pipeline.run(IMG).keys() == {"usable_leaf", "recon_error", "reconstruction"}


@pytest.mark.parametrize("index, images", [
    (1, {"healed", "warning"}),  # Early blight has a CycleGAN pair
    (3, set()),  # Leaf Mold does not
    (HEALTHY_IDX, {"warning"}),
])
def test_confident(monkeypatch, index, images):
    r = _run(monkeypatch, index, 0.9)
    assert r.keys() & {"healed", "warning"} == images
    assert r["tips"] == f"{TIPS[CLASSES[index]]} {GENERAL}"


@pytest.mark.parametrize("index", [1, HEALTHY_IDX])
def test_abstain_gives_general_tips_only(monkeypatch, index):
    r = _run(monkeypatch, index, 0.4)
    assert r["tips"] == GENERAL and not r.keys() & {"healed", "warning"}


def test_save(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", tmp_path)
    _run(monkeypatch, 1, 0.9, save=True)
    (folder,) = (tmp_path / "system").iterdir()
    names = {file.name for file in folder.iterdir()}
    assert names == {"result.json", "reconstruction.png", "healed.png", "warning.png"}
    saved = json.loads((folder / "result.json").read_text("utf-8"))
    assert saved["abstain"] is False and saved["nlp_label"] is None and "probs" not in saved
