"""CycleGAN. Must expose heal, show_disease and available_diseases.

Owner: Daniel Merced
"""

import numpy as np
import tensorflow as tf
from PIL import Image, ImageFilter
import keras
from keras import layers
from config import DATA_DIR, GAN_DISEASES, GAN_SIZE, MODEL_DIR, OUTPUT_DIR, SEED
from preprocess import from_gan_range, load_image, to_gan_range

CROP_FROM = 142
HEAL_MEDIAN_SIZE = 3
DEFAULTS = {
    "filters": 64,
    "residual_blocks": 6,
    "upsample": "transpose",
    "learning_rate": 2e-4,
    "beta_1": 0.5,
    "lambda_cycle": 10.0,
    "lambda_identity": 0.5,
    "epochs": 40,
    "decay_from_epoch": 20,
}
_loaded_generators = {}


def disease_slug(disease):
    """Input: full class name, e.g. Tomato___Early_blight. Output: its models/gan folder name, e.g. early_blight."""

    return disease.split("___")[1].lower()


def generator_path(disease, direction):
    """Input: full class name and "G" (heal) or "F" (show disease). Output: path of that generator's .keras file."""

    return MODEL_DIR / "gan" / disease_slug(disease) / f"{direction}.keras"


@keras.saving.register_keras_serializable(package="plant_doctor")
class ReflectionPadding2D(layers.Layer):
    """Pads height and width by mirroring the border, so the generator does not learn dark edges from zero padding."""

    def __init__(self, padding=1, **kwargs):
        super().__init__(**kwargs)
        self.padding = padding

    def call(self, inputs):
        p = self.padding
        return tf.pad(inputs, [[0, 0], [p, p], [p, p], [0, 0]], mode="REFLECT")

    def compute_output_shape(self, input_shape):
        batch, height, width, channels = input_shape
        grow = 2 * self.padding
        return (batch, None if height is None else height + grow, None if width is None else width + grow, channels)

    def get_config(self):
        return {**super().get_config(), "padding": self.padding}


def instance_norm():
    """Output: a layer that normalizes each channel of each image on its own (instance normalization)."""

    return layers.GroupNormalization(groups=-1, epsilon=1e-5)


def residual_block(features, filter_count):
    """Input: feature map and its channel count. Output: same-shaped feature map with a skip connection."""

    shortcut = features
    for step in range(2):
        features = ReflectionPadding2D(1)(features)
        features = layers.Conv2D(filter_count, 3, use_bias=False)(features)
        features = instance_norm()(features)
        if step == 0:
            features = layers.ReLU()(features)
    return layers.Add()([shortcut, features])


def build_generator(filters=64, residual_blocks=6, upsample="transpose", name="generator"):
    """Input: base filter count, number of residual blocks, and "transpose" or "resize" upsampling. Output: Keras model, (None, 128, 128, 3) in [-1, 1] -> same shape in [-1, 1].

    "transpose" uses Conv2DTranspose, as in the systems doc. "resize" doubles the size with bilinear resizing and then applies a Conv2D, which avoids the grainy checkerboard texture that transposed convolutions can leave."""

    image_input = layers.Input(shape=(GAN_SIZE, GAN_SIZE, 3))
    features = ReflectionPadding2D(3)(image_input)
    features = layers.Conv2D(filters, 7, use_bias=False)(features)
    features = layers.ReLU()(instance_norm()(features))

    for multiplier in [2, 4]:
        features = layers.Conv2D(filters * multiplier, 3, strides=2, padding="same", use_bias=False)(features)
        features = layers.ReLU()(instance_norm()(features))

    for _ in range(residual_blocks):
        features = residual_block(features, filters * 4)

    for multiplier in [2, 1]:
        if upsample == "resize":
            features = layers.UpSampling2D(2, interpolation="bilinear")(features)
            features = ReflectionPadding2D(1)(features)
            features = layers.Conv2D(filters * multiplier, 3, use_bias=False)(features)
        elif upsample == "transpose":
            features = layers.Conv2DTranspose(filters * multiplier, 3, strides=2, padding="same", use_bias=False)(features)
        else:
            raise ValueError(f'upsample must be "transpose" or "resize", not {upsample!r}')
        features = layers.ReLU()(instance_norm()(features))

    features = ReflectionPadding2D(3)(features)
    image_output = layers.Conv2D(3, 7, activation="tanh")(features)
    return keras.Model(image_input, image_output, name=name)


def build_discriminator(filters=64, name="discriminator"):
    """Input: base filter count. Output: PatchGAN Keras model, (None, 128, 128, 3) in [-1, 1] -> (None, 16, 16, 1) real/fake scores."""

    image_input = layers.Input(shape=(GAN_SIZE, GAN_SIZE, 3))
    features = layers.Conv2D(filters, 4, strides=2, padding="same")(image_input)
    features = layers.LeakyReLU(0.2)(features)
    for multiplier, stride in [(2, 2), (4, 2), (8, 1)]:
        features = layers.Conv2D(filters * multiplier, 4, strides=stride, padding="same", use_bias=False)(features)
        features = layers.LeakyReLU(0.2)(instance_norm()(features))
    patch_scores = layers.Conv2D(1, 4, padding="same")(features)
    return keras.Model(image_input, patch_scores, name=name)


class CycleGAN(keras.Model):
    """Trains G (diseased -> healthy) and F (healthy -> diseased) with two discriminators. Fit it on a dataset of (diseased, healthy) batches."""

    LOG_NAMES = ["G_loss", "F_loss", "cycle_loss", "D_healthy_loss", "D_diseased_loss", "D_healthy_acc", "D_diseased_acc"]

    def __init__(self, filters=64, residual_blocks=6, lambda_cycle=10.0, lambda_identity=0.5, upsample="transpose", **kwargs):
        super().__init__(**kwargs)
        self.G = build_generator(filters, residual_blocks, upsample, name="G")
        self.F = build_generator(filters, residual_blocks, upsample, name="F")
        self.D_healthy = build_discriminator(filters, name="D_healthy")
        self.D_diseased = build_discriminator(filters, name="D_diseased")
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity
        self.trackers = {log_name: keras.metrics.Mean(name=log_name) for log_name in self.LOG_NAMES}

    @property
    def metrics(self):
        """Keras resets these at the start of every epoch, so each logged value is the mean over the epoch so far."""
        return list(self.trackers.values())

    def compile(self, learning_rate=2e-4, beta_1=0.5):
        super().compile()
        self.optimizers = {
            name: keras.optimizers.Adam(learning_rate, beta_1=beta_1)
            for name in ["G", "F", "D_healthy", "D_diseased"]
        }

    def call(self, diseased, training=False):
        return self.G(diseased, training=training)

    @staticmethod
    def _adversarial_loss(scores, target):
        return tf.reduce_mean(tf.square(scores - target))

    def _discriminator_loss(self, real_scores, fake_scores):
        return 0.5 * (self._adversarial_loss(real_scores, 1.0) + self._adversarial_loss(fake_scores, 0.0))

    @staticmethod
    def _accuracy(real_scores, fake_scores):
        right_on_real = tf.reduce_mean(tf.cast(real_scores > 0.5, tf.float32))
        right_on_fake = tf.reduce_mean(tf.cast(fake_scores < 0.5, tf.float32))
        return 0.5 * (right_on_real + right_on_fake)

    def train_step(self, data):
        diseased, healthy = data

        with tf.GradientTape(persistent=True) as tape:
            fake_healthy = self.G(diseased, training=True)
            fake_diseased = self.F(healthy, training=True)
            cycled_diseased = self.F(fake_healthy, training=True)
            cycled_healthy = self.G(fake_diseased, training=True)
            same_healthy = self.G(healthy, training=True)
            same_diseased = self.F(diseased, training=True)

            real_healthy_scores = self.D_healthy(healthy, training=True)
            fake_healthy_scores = self.D_healthy(fake_healthy, training=True)
            real_diseased_scores = self.D_diseased(diseased, training=True)
            fake_diseased_scores = self.D_diseased(fake_diseased, training=True)

            cycle_loss = tf.reduce_mean(tf.abs(diseased - cycled_diseased)) + tf.reduce_mean(tf.abs(healthy - cycled_healthy))
            weighted_cycle = self.lambda_cycle * cycle_loss
            identity_weight = self.lambda_cycle * self.lambda_identity
            G_identity = identity_weight * tf.reduce_mean(tf.abs(healthy - same_healthy))
            F_identity = identity_weight * tf.reduce_mean(tf.abs(diseased - same_diseased))

            G_adversarial = self._adversarial_loss(fake_healthy_scores, 1.0)
            F_adversarial = self._adversarial_loss(fake_diseased_scores, 1.0)
            G_loss = G_adversarial + weighted_cycle + G_identity
            F_loss = F_adversarial + weighted_cycle + F_identity
            D_healthy_loss = self._discriminator_loss(real_healthy_scores, fake_healthy_scores)
            D_diseased_loss = self._discriminator_loss(real_diseased_scores, fake_diseased_scores)

        for name, loss in [("G", G_loss), ("F", F_loss), ("D_healthy", D_healthy_loss), ("D_diseased", D_diseased_loss)]:
            network = getattr(self, name)
            gradients = tape.gradient(loss, network.trainable_variables)
            self.optimizers[name].apply_gradients(zip(gradients, network.trainable_variables))
        del tape

        step_values = {
            "G_loss": G_loss,
            "F_loss": F_loss,
            "cycle_loss": cycle_loss,
            "D_healthy_loss": D_healthy_loss,
            "D_diseased_loss": D_diseased_loss,
            "D_healthy_acc": self._accuracy(real_healthy_scores, fake_healthy_scores),
            "D_diseased_acc": self._accuracy(real_diseased_scores, fake_diseased_scores),
        }
        for log_name, value in step_values.items():
            self.trackers[log_name].update_state(value)
        return {log_name: tracker.result() for log_name, tracker in self.trackers.items()}

    def save_generators(self, disease):
        """Input: full class name. Output: none. Writes G.keras and F.keras to models/gan/<disease_slug>/."""

        folder = generator_path(disease, "G").parent
        folder.mkdir(parents=True, exist_ok=True)
        self.G.save(folder / "G.keras")
        self.F.save(folder / "F.keras")


class LinearDecay(keras.callbacks.Callback):
    """Keeps the learning rate fixed until decay_from_epoch, then lowers it in a straight line to 0 at the last epoch."""

    def __init__(self, learning_rate, decay_from_epoch, epochs):
        super().__init__()
        self.learning_rate = learning_rate
        self.decay_from_epoch = decay_from_epoch
        self.epochs = epochs

    def on_epoch_begin(self, epoch, logs=None):
        remaining = max(self.epochs - self.decay_from_epoch, 1)
        scale = 1.0 if epoch < self.decay_from_epoch else max(0.0, 1.0 - (epoch - self.decay_from_epoch) / remaining)
        for optimizer in self.model.optimizers.values():
            optimizer.learning_rate.assign(self.learning_rate * scale)


class SampleGrid(keras.callbacks.Callback):
    """Saves outputs/gan/grid_epoch_NNN.png at epoch 1 and every 5 epochs. Rows: diseased, G(diseased), F(G(diseased)), healthy, F(healthy)."""

    def __init__(self, diseased_samples, healthy_samples, folder=OUTPUT_DIR / "gan", every=5):
        super().__init__()
        self.diseased_samples = diseased_samples
        self.healthy_samples = healthy_samples
        self.folder = folder
        self.every = every

    def on_epoch_end(self, epoch, logs=None):
        epoch_number = epoch + 1
        if epoch_number != 1 and epoch_number % self.every:
            return
        healed = self.model.G(self.diseased_samples, training=False)
        rows = [
            self.diseased_samples,
            healed,
            self.model.F(healed, training=False),
            self.healthy_samples,
            self.model.F(self.healthy_samples, training=False),
        ]
        grid = np.concatenate([np.concatenate(list(np.asarray(row)), axis=1) for row in rows], axis=0)
        self.folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray((from_gan_range(grid) * 255).astype("uint8")).save(self.folder / f"grid_epoch_{epoch_number:03d}.png")


def _read_photo(path, augment):
    photo = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    if augment:
        photo = tf.image.resize(photo, (CROP_FROM, CROP_FROM))
        photo = tf.image.random_crop(photo, (GAN_SIZE, GAN_SIZE, 3))
        photo = tf.image.random_flip_left_right(photo)
    else:
        photo = tf.image.resize(photo, (GAN_SIZE, GAN_SIZE))
    return to_gan_range(tf.cast(photo, tf.float32) / 255.0)


def photo_dataset(split, class_name, augment=None, shuffle=None):
    """Input: "train", "val" or "test", and a full class name. Output: tf.data.Dataset of single (128, 128, 3) float32 photos in [-1, 1].

    The train split is augmented (resize to 142, random 128 crop, random flip) and shuffled by default."""

    import pandas as pd
    from config import CLASSES

    augment = split == "train" if augment is None else augment
    shuffle = split == "train" if shuffle is None else shuffle
    table = pd.read_csv(DATA_DIR / "processed" / f"{split}.csv")
    paths = [str(DATA_DIR / path) for path in table.loc[table.label == CLASSES.index(class_name), "path"]]
    dataset = tf.data.Dataset.from_tensor_slices(paths)
    if shuffle:
        dataset = dataset.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    return dataset.map(lambda path: _read_photo(path, augment), num_parallel_calls=tf.data.AUTOTUNE)


def paired_dataset(split, disease, batch_size=1):
    """Input: split name, full disease class name, batch size. Output: dataset of (diseased, healthy) batches for CycleGAN.fit.

    The two sets are unpaired. Each epoch stops when the smaller set runs out."""

    diseased = photo_dataset(split, disease)
    healthy = photo_dataset(split, "Tomato___healthy")
    return tf.data.Dataset.zip((diseased, healthy)).batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)


def available_diseases():
    """Output: the names in config.GAN_DISEASES that have a G.keras file, in that order."""

    return [disease for disease in GAN_DISEASES if generator_path(disease, "G").exists()]


def _load_generator(disease, direction):
    key = (disease, direction)
    if key not in _loaded_generators:
        _loaded_generators[key] = keras.models.load_model(generator_path(disease, direction), compile=False)
    return _loaded_generators[key]


def _translate(image, disease, direction):
    generator = _load_generator(disease, direction)
    image_batch = to_gan_range(load_image(image, GAN_SIZE))[None]
    translated = np.asarray(generator(image_batch, training=False))[0]
    return np.round(from_gan_range(translated) * 255).astype("uint8")


def smooth(image):
    """Input: (128, 128, 3) uint8 image. Output: the same image after a HEAL_MEDIAN_SIZE x HEAL_MEDIAN_SIZE median filter, which removes the fine grain that G adds."""

    return np.asarray(Image.fromarray(image).filter(ImageFilter.MedianFilter(HEAL_MEDIAN_SIZE)))


def heal(image, disease="Tomato___Early_blight", smoothed=True):
    """Input: uint8 RGB array (H, W, 3) or image path, a full disease class name, and whether to smooth. Output: (128, 128, 3) uint8 image of the leaf without the disease.

    G adds a fine grain that hides traces of the lesions, so the app gets a median-filtered image. Pass smoothed=False for the raw generator output."""

    healed = _translate(image, disease, "G")
    return smooth(healed) if smoothed else healed


def show_disease(image, disease="Tomato___Early_blight"):
    """Input: uint8 RGB array (H, W, 3) or image path, and a full disease class name. Output: (128, 128, 3) uint8 image of the leaf with signs of the disease."""

    return _translate(image, disease, "F")


if __name__ == "__main__":
    generator = build_generator()
    assert generator.input_shape == generator.output_shape == (None, GAN_SIZE, GAN_SIZE, 3)
    assert build_generator(upsample="resize").output_shape == (None, GAN_SIZE, GAN_SIZE, 3)
    assert build_discriminator().output_shape == (None, 16, 16, 1)
    assert disease_slug("Tomato___Spider_mites Two-spotted_spider_mite") == "spider_mites two-spotted_spider_mite"
    random_batch = tf.random.uniform((1, GAN_SIZE, GAN_SIZE, 3), -1, 1)
    model = CycleGAN(filters=8, residual_blocks=1)
    model.compile()
    logs = model.train_step((random_batch, random_batch))
    assert all(np.isfinite(float(value)) for value in logs.values()), "A training loss is not finite."
    print("CycleGAN built and one training step ran successfully.")
