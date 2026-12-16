"""Contract tests. Run from the repo root before every merge: pytest -q -k <your_model>"""
import sys

import numpy as np

sys.path.insert(0, "src")
from config import CLASSES, NUM_CLASSES

# odd size on purpose
IMG = np.random.default_rng(1).integers(0, 256, (300, 220, 3), dtype=np.uint8)


def _is_probs(p):
    assert isinstance(p, np.ndarray) and p.shape == (NUM_CLASSES,)
    assert np.all(p >= 0) and abs(float(p.sum()) - 1) < 1e-3


def _is_img(x):
    assert isinstance(x, np.ndarray) and x.shape == (128, 128, 3) and x.dtype == np.uint8


def test_cnn():
    import cnn_model
    _is_probs(cnn_model.predict_image(IMG))


def test_nlp():
    import nlp_model
    _is_probs(nlp_model.predict_text("brown rings on lower leaves"))
    assert np.allclose(nlp_model.predict_text(""), 1 / NUM_CLASSES)


def test_ae():
    import ae_model
    ok, err = ae_model.check_leaf(IMG)
    assert isinstance(ok, (bool, np.bool_)) and isinstance(err, float) and err >= 0
    _is_img(ae_model.reconstruct(IMG))


def test_gan():
    import gan_model
    ds = gan_model.available_diseases()
    assert ds and all(d in CLASSES for d in ds)
    healed = gan_model.heal(IMG, ds[0])
    _is_img(healed)
    _is_img(gan_model.show_disease(healed, ds[0]))  # output must feed back in


def test_pipeline_keys():
    from pipeline import run
    r = run(IMG, "yellow spots", save=False)
    assert {"usable_leaf", "recon_error", "reconstruction"} <= r.keys()
    if r["usable_leaf"]:
        assert r["label"] in CLASSES and 0 <= r["confidence"] <= 1


def test_pipeline_images(monkeypatch):
    """make_images skips the images without trained weights, and returns them with a trained GAN."""
    import mocks
    import pipeline
    disease, healthy = mocks.available_diseases()[0], CLASSES[pipeline.HEALTHY_IDX]

    monkeypatch.setattr(pipeline, "gan_model", mocks)
    monkeypatch.setattr(mocks, "available_diseases", list)
    assert pipeline.make_images(IMG, disease) == {}
    assert pipeline.make_images(IMG, healthy) == {}

    monkeypatch.setattr(mocks, "available_diseases", lambda: [disease])
    assert pipeline.make_images(IMG, disease).keys() == {"healed", "warning"}
    assert pipeline.make_images(IMG, healthy).keys() == {"warning"}
