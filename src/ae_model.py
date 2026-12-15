"""Autoencoder input gate. Must expose check_leaf and reconstruct.

The autoencoder learns to rebuild tomato leaf photos only, so a photo that is not
a usable tomato leaf should rebuild badly. check_leaf compares that rebuilding
error against a threshold taken from the validation leaves, and the pipeline
stops when the error is too high.

Owner: Mohiveer Kahlon
"""

import json

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from config import CNN_SIZE, MODEL_DIR, SEED
from preprocess import load_image

AE_DIR = MODEL_DIR / "ae"
WEIGHTS_PATH = AE_DIR / "ae.keras"
ENCODER_PATH = AE_DIR / "encoder.keras"
THRESHOLD_PATH = AE_DIR / "thresholds.json"

ENCODER_FILTERS = [32, 64, 128, 256]  # one entry per encoder block, in order

_loaded_model = None
_loaded_thresholds = None


def build_autoencoder(latent_dim=128, blocks=4, batch_norm=True, noise_std=0.0):
    """Input: latent width, number of encoder blocks, BatchNorm flag, training-only noise level.

    Output: an uncompiled Keras model, (None, 128, 128, 3) in [0, 1] -> the same shape in [0, 1].

    Each encoder block halves the height and width, so `blocks` also fixes the
    bottleneck feature map. `noise_std` above 0 makes a denoising autoencoder:
    GaussianNoise is active while training and inert at inference, so the target
    stays the clean photo.
    """

    assert 1 <= blocks <= len(ENCODER_FILTERS), f"blocks must be 1 to {len(ENCODER_FILTERS)}"
    filters = ENCODER_FILTERS[:blocks]
    bottleneck_size = CNN_SIZE // (2 ** blocks)

    def conv_block(features, layer, name):
        """Input: a tensor, a conv or deconv layer, a name stem. Output: the tensor after conv, ReLU and optional BatchNorm."""
        features = layer(features)
        features = layers.Activation("relu", name=f"{name}_relu")(features)
        if batch_norm:
            features = layers.BatchNormalization(name=f"{name}_bn")(features)
        return features

    photo_input = layers.Input(shape=(CNN_SIZE, CNN_SIZE, 3), name="photo")
    features = photo_input
    if noise_std > 0:
        features = layers.GaussianNoise(noise_std, name="train_noise")(features)

    for block_index, filter_count in enumerate(filters, start=1):
        features = conv_block(
            features,
            layers.Conv2D(filter_count, 3, strides=2, padding="same", name=f"encode_{block_index}"),
            f"encode_{block_index}",
        )

    features = layers.Flatten(name="flatten")(features)
    latent = layers.Dense(latent_dim, name="latent")(features)

    features = layers.Dense(bottleneck_size * bottleneck_size * filters[-1], activation="relu", name="expand")(latent)
    features = layers.Reshape((bottleneck_size, bottleneck_size, filters[-1]), name="unflatten")(features)

    for block_index, filter_count in enumerate(reversed(filters), start=1):
        features = conv_block(
            features,
            layers.Conv2DTranspose(filter_count, 3, strides=2, padding="same", name=f"decode_{block_index}"),
            f"decode_{block_index}",
        )

    rebuilt_photo = layers.Conv2D(3, 3, padding="same", activation="sigmoid", name="rebuilt")(features)

    return tf.keras.Model(inputs=photo_input, outputs=rebuilt_photo, name="ae_model")


def split_encoder(autoencoder):
    """Input: a model from build_autoencoder. Output: a Keras model ending at the latent layer, for the latent-space plots."""

    return tf.keras.Model(
        inputs=autoencoder.input,
        outputs=autoencoder.get_layer("latent").output,
        name="ae_encoder",
    )


def photo_errors(original_batch, rebuilt_batch):
    """Input: two float batches (N, 128, 128, 3) in [0, 1]. Output: float64 (N,) mean squared error per photo.

    check_leaf and the threshold search both call this, so the two numbers are
    always measured the same way.
    """

    squared_error = (np.asarray(original_batch, dtype="float64") - np.asarray(rebuilt_batch, dtype="float64")) ** 2
    return squared_error.mean(axis=(1, 2, 3))


def load_thresholds():
    """Input: none. Output: (low, high) float error limits from models/ae/thresholds.json, loaded once per process.

    The gate rejects a photo whose error is above `high`, which is the obvious
    case, and also one whose error is below `low`. A blurred or very dark photo
    holds almost no detail, so the model rebuilds it more accurately than a real
    leaf: its error lands below the leaves rather than above them, and a one-sided
    rule cannot see it. See Experiment 7 in notebooks/04_ae.ipynb.

    A file with no `threshold_low` gives a low bound of 0, which is the old
    one-sided behaviour.
    """

    global _loaded_thresholds

    if _loaded_thresholds is None:
        saved = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
        _loaded_thresholds = (float(saved.get("threshold_low", 0.0)), float(saved["threshold"]))

    return _loaded_thresholds


def load_autoencoder():
    """Input: none. Output: the trained model from models/ae/ae.keras, loaded once per process."""

    global _loaded_model

    if _loaded_model is None:
        _loaded_model = tf.keras.models.load_model(WEIGHTS_PATH)

    return _loaded_model


def _rebuild(image):
    """Input: uint8 RGB array (H, W, 3) or image path. Output: (scaled input, rebuilt output), both (128, 128, 3) float32 in [0, 1]."""

    scaled_photo = load_image(image, CNN_SIZE)
    rebuilt_photo = load_autoencoder().predict(scaled_photo[None], verbose=0)[0]
    return scaled_photo, rebuilt_photo


def check_leaf(image):
    """Input: uint8 RGB array (H, W, 3) or image path. Output: (usable, error) - whether the error is inside the accepted band, and the error itself.

    A photo the model rebuilds badly is not a tomato leaf. A photo it rebuilds
    far too well holds too little detail to diagnose. Both are refused. This
    never raises on a rejection; it returns False.
    """

    low, high = load_thresholds()
    scaled_photo, rebuilt_photo = _rebuild(image)
    error = float(photo_errors(scaled_photo[None], rebuilt_photo[None])[0])
    return bool(low <= error <= high), error


def reconstruct(image):
    """Input: uint8 RGB array (H, W, 3) or image path. Output: uint8 (128, 128, 3) RGB, the photo as the autoencoder rebuilds it.

    This accepts and rejects nothing. The app shows it for rejected photos too,
    so the user can see what the model made of their photo.
    """

    _, rebuilt_photo = _rebuild(image)
    return (np.clip(rebuilt_photo, 0.0, 1.0) * 255).round().astype("uint8")


if __name__ == "__main__":
    untrained_model = build_autoencoder()
    assert untrained_model.input_shape == (None, CNN_SIZE, CNN_SIZE, 3), untrained_model.input_shape
    assert untrained_model.output_shape == (None, CNN_SIZE, CNN_SIZE, 3), untrained_model.output_shape
    assert untrained_model.get_layer("latent").output.shape[-1] == 128

    shallow_model = build_autoencoder(latent_dim=32, blocks=3, batch_norm=False)
    assert shallow_model.get_layer("latent").output.shape[-1] == 32
    assert not any("_bn" in layer.name for layer in shallow_model.layers), "batch_norm=False still added BatchNorm."
    assert shallow_model.get_layer("unflatten").output.shape[1:] == (16, 16, 128), "3 blocks should leave a 16x16 bottleneck."

    denoising_model = build_autoencoder(noise_std=0.1)
    assert denoising_model.get_layer("train_noise").stddev == 0.1

    grey_batch = np.full((2, CNN_SIZE, CNN_SIZE, 3), 0.5, dtype="float32")
    rebuilt_batch = untrained_model(grey_batch, training=False).numpy()
    assert rebuilt_batch.min() >= 0 and rebuilt_batch.max() <= 1, "The sigmoid output left [0, 1]."

    errors = photo_errors(grey_batch, rebuilt_batch)
    assert errors.shape == (2,) and np.all(errors >= 0), errors
    assert photo_errors(grey_batch, grey_batch).max() == 0, "An exact rebuild should have zero error."

    noisy_batch = grey_batch + np.random.default_rng(SEED).normal(0, 0.05, grey_batch.shape)
    assert photo_errors(grey_batch, noisy_batch).min() > 0, "Different photos should have a positive error."

    print(f"Autoencoder built and tested successfully. Parameters: {untrained_model.count_params():,}")
