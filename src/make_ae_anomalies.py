"""Write the autoencoder's anomaly set to data/processed/ae_anomalies/.

The set is for evaluation only. The threshold comes from the validation leaves,
so nothing here is used to fit the model or to pick the threshold.

Two groups, both 128x128 RGB PNG:

- `nonleaf_*`: real photos of things that are not leaves. The gate should reject
  these, because the model never learned to rebuild them.
- `degraded_*`: real tomato leaves spoiled the way a phone photo goes wrong -
  out of focus, shaken, too dark, blown out, too close, crushed by compression,
  or half covered. The gate should reject these too, because a photo this bad
  cannot be diagnosed even when a leaf is in it.

Degraded leaves come from the test split only, so the autoencoder has never seen
them clean.

Owner: Mohiveer Kahlon
"""

import io
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from config import CNN_SIZE, DATA_DIR, SEED
from preprocess import load_image

ANOMALY_DIR = DATA_DIR / "processed" / "ae_anomalies"
NONLEAF_COUNT = 300
DEGRADED_PER_KIND = 29  # 7 kinds, so about 200 degraded leaves

# Imagenette: 10 everyday object classes as real photographs, none of them plants.
# CIFAR-10 is the offline fallback, but it is 32x32, so its photos look nothing
# like a phone camera once enlarged. See the Limits section of the design doc.
IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"


def fetch_imagenette(count):
    """Input: how many photos to keep. Output: a list of PIL RGB images, or None when the download fails."""

    try:
        with urllib.request.urlopen(IMAGENETTE_URL, timeout=120) as response:
            archive_bytes = response.read()
    except OSError as download_error:
        print(f"Imagenette download failed ({download_error}). Falling back to CIFAR-10.")
        return None

    photos = []
    with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as archive:
        members = [m for m in archive.getmembers() if m.isfile() and m.name.lower().endswith(".jpeg")]
        # Spread the choice over the whole archive so the classes stay mixed.
        chosen = np.random.default_rng(SEED).choice(len(members), count, replace=False)

        for member_index in sorted(chosen):
            photo_bytes = archive.extractfile(members[member_index]).read()
            photos.append(Image.open(io.BytesIO(photo_bytes)).convert("RGB"))

    return photos


def fetch_cifar(count):
    """Input: how many photos to keep. Output: a list of PIL RGB images enlarged from 32x32 CIFAR-10."""

    import tensorflow as tf

    (images, _), _ = tf.keras.datasets.cifar10.load_data()
    chosen = np.random.default_rng(SEED).choice(len(images), count, replace=False)
    return [Image.fromarray(images[index]) for index in chosen]


def save_square(photo, path):
    """Input: a PIL image and an output path. Output: none. Writes a 128x128 uint8 RGB PNG.

    This resizes through preprocess.load_image, the same path check_leaf uses, so
    the evaluation photos and the live photos are resized identically.
    """

    scaled_photo = load_image(photo, CNN_SIZE)
    Image.fromarray((scaled_photo * 255).round().astype("uint8")).save(path)


def blur_photo(photo):
    """Input: a PIL image. Output: the photo far out of focus."""
    return photo.filter(ImageFilter.GaussianBlur(radius=max(photo.width, photo.height) / 40))


def shake_photo(photo):
    """Input: a PIL image. Output: the photo with horizontal motion blur, as if the hand moved.

    PIL's Kernel filter stops at 5x5, which is far too small to smear a 256-pixel
    photo, so this averages shifted copies instead. The smear is 9% of the photo
    wide, which survives the resize to 128.
    """

    pixels = np.asarray(photo, dtype="float32")
    smear_width = int(min(photo.size) * 0.09) | 1  # odd, so the smear stays centred
    padding = smear_width // 2

    padded = np.pad(pixels, ((0, 0), (padding, padding), (0, 0)), mode="edge")
    shifted = [padded[:, offset:offset + pixels.shape[1]] for offset in range(smear_width)]

    return Image.fromarray(np.mean(shifted, axis=0).round().astype("uint8"))


def darken_photo(photo):
    """Input: a PIL image. Output: the photo heavily underexposed, as in a shaded garden at dusk."""
    return ImageEnhance.Brightness(photo).enhance(0.12)


def blow_out_photo(photo):
    """Input: a PIL image. Output: the photo overexposed, as in direct midday sun."""
    return ImageEnhance.Brightness(photo).enhance(2.8)


def crop_too_close(photo):
    """Input: a PIL image. Output: a tiny centre crop, so the leaf's shape is gone and only texture is left."""
    side = int(min(photo.size) * 0.12)
    left, top = (photo.width - side) // 2, (photo.height - side) // 2
    return photo.crop((left, top, left + side, top + side))


def crush_photo(photo):
    """Input: a PIL image. Output: the photo shrunk and saved as very low quality JPEG, as a chat app would pass it on.

    Crushing at full size does little once the photo is resized to 128, because
    the resize averages the 8x8 JPEG blocks away. Shrinking first makes the
    blocks large enough to survive, which is what a forwarded photo looks like.
    """

    small_side = max(32, min(photo.size) // 4)
    shrunk = photo.resize((small_side, small_side), Image.BILINEAR)

    buffer = io.BytesIO()
    shrunk.save(buffer, format="JPEG", quality=5)
    buffer.seek(0)

    return Image.open(buffer).convert("RGB")


def cover_photo(photo):
    """Input: a PIL image. Output: the photo with most of the leaf hidden behind a dark block, as a thumb would."""
    covered = photo.copy()
    block = Image.new("RGB", (covered.width, int(covered.height * 0.62)), (18, 16, 14))
    covered.paste(block, (0, covered.height - block.height))
    return covered


DEGRADATIONS = {
    "blur": blur_photo,
    "shake": shake_photo,
    "dark": darken_photo,
    "blownout": blow_out_photo,
    "tooclose": crop_too_close,
    "crushed": crush_photo,
    "covered": cover_photo,
}


def write_nonleaf():
    """Input: none. Output: the number of nonleaf_*.png files written."""

    photos = fetch_imagenette(NONLEAF_COUNT) or fetch_cifar(NONLEAF_COUNT)

    for photo_index, photo in enumerate(photos):
        save_square(photo, ANOMALY_DIR / f"nonleaf_{photo_index:03d}.png")

    return len(photos)


def write_degraded():
    """Input: none. Output: the number of degraded_*.png files written.

    Each kind of damage gets its own leaves, and no leaf is used twice.
    """

    test_rows = pd.read_csv(DATA_DIR / "processed" / "test.csv")
    needed = DEGRADED_PER_KIND * len(DEGRADATIONS)
    assert len(test_rows) >= needed, f"The test split has {len(test_rows)} photos, but {needed} are needed."

    # Sampling across the whole split keeps all 10 classes in the group.
    chosen = np.random.default_rng(SEED).choice(len(test_rows), needed, replace=False)
    written = 0

    for kind_index, (kind_name, degrade) in enumerate(DEGRADATIONS.items()):
        for photo_index in range(DEGRADED_PER_KIND):
            row = test_rows.iloc[chosen[kind_index * DEGRADED_PER_KIND + photo_index]]
            leaf_photo = Image.open(DATA_DIR / row["path"]).convert("RGB")
            save_square(degrade(leaf_photo), ANOMALY_DIR / f"degraded_{kind_name}_{photo_index:03d}.png")
            written += 1

    return written


def main():
    """Write both anomaly groups and print what was saved."""

    ANOMALY_DIR.mkdir(parents=True, exist_ok=True)
    nonleaf_total = write_nonleaf()
    degraded_total = write_degraded()

    print(f"{nonleaf_total} non-leaf photos and {degraded_total} degraded leaves in {ANOMALY_DIR}")
    print(f"Damage kinds: {', '.join(DEGRADATIONS)}")


if __name__ == "__main__":
    main()
