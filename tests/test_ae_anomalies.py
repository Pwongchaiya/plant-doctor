"""Tests for the autoencoder's anomaly builder. Run from the repo root: pytest -q tests/test_ae_anomalies.py

These use a synthetic leaf, so they need none of the downloaded photos and run in CI.
"""
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, "src")
from config import CNN_SIZE
from make_ae_anomalies import DEGRADATIONS, save_square
from preprocess import load_image

LEAF_SIZE = 256


@pytest.fixture
def leaf_photo():
    """Output: a 256x256 PIL image of a green blob with texture, standing in for a leaf photo."""
    height_grid, width_grid = np.mgrid[0:LEAF_SIZE, 0:LEAF_SIZE]
    middle = LEAF_SIZE // 2
    blob = ((width_grid - middle) / 90.0) ** 2 + ((height_grid - middle) / 60.0) ** 2 < 1

    pixels = np.where(blob[..., None], [40, 120, 50], [200, 200, 200]).astype("uint8")
    texture = np.random.default_rng(0).integers(0, 40, pixels.shape, dtype="uint8")
    return Image.fromarray(np.where(blob[..., None], pixels + texture, pixels))


def scaled(photo):
    """Input: a PIL image. Output: the photo as float32 (128, 128, 3) in [0, 1], resized the way the gate resizes."""
    return load_image(photo, CNN_SIZE)


def test_every_damage_kind_is_saveable(tmp_path, leaf_photo):
    """Each kind must end up as a 128x128 uint8 RGB PNG, which is what the gate reads."""
    for kind_name, degrade in DEGRADATIONS.items():
        path = tmp_path / f"degraded_{kind_name}_000.png"
        save_square(degrade(leaf_photo), path)

        saved = np.asarray(Image.open(path))
        assert saved.shape == (CNN_SIZE, CNN_SIZE, 3), f"{kind_name} saved {saved.shape}"
        assert saved.dtype == np.uint8, f"{kind_name} saved {saved.dtype}"


def test_damage_survives_the_resize(leaf_photo):
    """A damaged photo must still look damaged at 128x128.

    Damage applied at full size can wash out when the photo is shrunk, which
    would quietly fill the anomaly set with photos that are not anomalies.
    """
    clean = scaled(leaf_photo)

    for kind_name, degrade in DEGRADATIONS.items():
        difference = np.abs(scaled(degrade(leaf_photo)) - clean).mean()
        assert difference > 0.005, f"{kind_name} changes the photo by only {difference:.4f}"


def test_shake_smears_sideways(leaf_photo):
    """Motion blur must be directional, otherwise it is just a second blur kind."""
    shaken = scaled(DEGRADATIONS["shake"](leaf_photo))

    across = np.abs(np.diff(shaken, axis=1)).mean()
    down = np.abs(np.diff(shaken, axis=0)).mean()
    assert across < down, f"detail across {across:.4f} should be below detail down {down:.4f}"


def test_blur_and_dark_lose_detail(leaf_photo):
    """Out of focus and underexposed photos must both hold less detail than the clean photo."""
    clean_detail = np.abs(np.diff(scaled(leaf_photo), axis=1)).mean()

    for kind_name in ["blur", "dark", "crushed"]:
        damaged_detail = np.abs(np.diff(scaled(DEGRADATIONS[kind_name](leaf_photo)), axis=1)).mean()
        assert damaged_detail < clean_detail, f"{kind_name} kept {damaged_detail:.4f} of {clean_detail:.4f}"


def test_kind_names_fit_the_file_pattern():
    """The notebook reads the damage kind back out of the file name, so a kind cannot contain an underscore."""
    assert len(DEGRADATIONS) == 7, f"expected 7 damage kinds, found {len(DEGRADATIONS)}"

    for kind_name in DEGRADATIONS:
        assert kind_name.isalnum(), f"{kind_name} would break degraded_<kind>_<index>.png"
