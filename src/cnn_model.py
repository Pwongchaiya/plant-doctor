"""CNN disease classifier. Must expose predict_image(image) -> (10,) probabilities.

Owner: Phakphoom Wongchaiya
"""

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers
from config import CNN_SIZE, MODEL_DIR, NUM_CLASSES
from preprocess import load_image

WEIGHTS_PATH = MODEL_DIR / "cnn" / "cnn.keras"
_loaded_model = None


def build_model(dropout_rate=0.3, kernel_size=3):
    """Input: dropout rate before the softmax layer, conv kernel size. Output: an uncompiled Keras model, (None, 128, 128, 3) in [0, 1] -> (None, 10) softmax."""

    image_input = layers.Input(shape=(CNN_SIZE, CNN_SIZE, 3))
    features = layers.RandomFlip("horizontal_and_vertical")(image_input)
    features = layers.RandomRotation(0.1)(features)
    features = layers.RandomZoom(0.1)(features)
    features = layers.RandomBrightness(0.2, value_range=(0, 1))(features)
    features = layers.RandomContrast(0.2, value_range=(0, 1))(features)

    for filter_count in [32, 64, 128]:
        features = layers.Conv2D(filter_count, kernel_size, padding="same", activation="relu")(features)
        features = layers.BatchNormalization()(features)
        features = layers.MaxPooling2D()(features)

    features = layers.Conv2D(128, kernel_size, padding="same", activation="relu", name="last_conv")(features)
    features = layers.GlobalAveragePooling2D()(features)
    features = layers.Dropout(dropout_rate)(features)
    class_probabilities = layers.Dense(NUM_CLASSES, activation="softmax")(features)

    return tf.keras.Model(inputs=image_input, outputs=class_probabilities, name="cnn_model")


def center_square(image):
    """Input: uint8 RGB array (H, W, 3), image path or PIL image. Output: PIL RGB image centre-cropped to a square, matching how the ship model was trained."""

    if isinstance(image, Image.Image):
        photo = image
    elif isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        photo = Image.open(image)
    else:
        photo = Image.fromarray(np.asarray(image).astype("uint8"))
    photo = photo.convert("RGB")
    side = min(photo.size)
    left, top = (photo.width - side) // 2, (photo.height - side) // 2
    return photo.crop((left, top, left + side, top + side))


def predict_image(image):
    """Input: uint8 RGB array (H, W, 3) or image path. Output: (10,) float32 probabilities in config.CLASSES order."""

    global _loaded_model

    if _loaded_model is None:
        _loaded_model = tf.keras.models.load_model(WEIGHTS_PATH)

    image_batch = load_image(center_square(image), CNN_SIZE)[None]

    return _loaded_model.predict(image_batch, verbose=0)[0].astype("float32")


if __name__ == "__main__":
    untrained_model = build_model()
    assert untrained_model.input_shape == (None, CNN_SIZE, CNN_SIZE, 3)
    assert untrained_model.output_shape == (None, NUM_CLASSES)
    assert build_model(kernel_size=5).get_layer("last_conv").kernel.shape[:2] == (5, 5), "kernel_size is not applied."
    blank_image_batch = np.zeros((1, CNN_SIZE, CNN_SIZE, 3), dtype="float32")
    probabilities = untrained_model(blank_image_batch, training=False).numpy()[0]
    assert abs(probabilities.sum() - 1.0) < 1e-3, "Probabilities do not sum to 1."
    wide_photo = np.zeros((60, 100, 3), dtype="uint8")
    wide_photo[:, 20:80] = 255
    cropped_photo = np.asarray(center_square(wide_photo))
    assert cropped_photo.shape == (60, 60, 3) and cropped_photo.min() == 255, "center_square does not keep the centre square."
    print("CNN model built and tested successfully.")
