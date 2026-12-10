"""Image loading and value-range conversion shared by every model."""
import numpy as np
from PIL import Image


def load_image(path_or_array, size: int) -> np.ndarray:
    """Return float32 array (size, size, 3) scaled to [0, 1].

    Input: file path, PIL image, or uint8 HxWx3 array."""
    img = path_or_array
    if not isinstance(img, Image.Image):
        if isinstance(img, (str, bytes)) or hasattr(img, "__fspath__"):
            img = Image.open(img)
        else:
            img = Image.fromarray(np.asarray(img).astype("uint8"))
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype="float32") / 255.0


def to_gan_range(x):
    """Map [0, 1] to [-1, 1] for the tanh generators."""
    return x * 2.0 - 1.0


def from_gan_range(x):
    """Map [-1, 1] back to [0, 1], clipped."""
    return np.clip((x + 1.0) / 2.0, 0.0, 1.0)
