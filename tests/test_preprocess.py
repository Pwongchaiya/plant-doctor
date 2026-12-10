"""Checks load_image's input types and the GAN range round trip."""
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "src")
from preprocess import from_gan_range, load_image, to_gan_range


def test_load_image_and_gan_range(tmp_path):
    arr = np.random.default_rng(0).integers(0, 256, (30, 22, 3), dtype=np.uint8)
    path = tmp_path / "leaf.png"
    Image.fromarray(arr).save(path)
    x = load_image(arr, 16)
    assert x.shape == (16, 16, 3) and x.dtype == np.float32
    assert 0 <= x.min() and 1 / 255 < x.max() <= 1
    for source in (path, str(path), Image.fromarray(arr)):
        assert np.array_equal(load_image(source, 16), x)
    assert to_gan_range(x).min() < 0
    assert np.allclose(from_gan_range(to_gan_range(x)), x, atol=1e-6)
