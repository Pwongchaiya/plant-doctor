"""Fake models that satisfy the contracts. Use with PLANT_DOCTOR_MOCK=1."""
import numpy as np

from config import GAN_DISEASES, NUM_CLASSES

_rng = np.random.default_rng(0)


def _probs():
    p = _rng.random(NUM_CLASSES).astype("float32")
    return p / p.sum()


def predict_image(img):
    return _probs()


def predict_text(text):
    return _probs() if text.strip() else np.full(NUM_CLASSES, 0.1, "float32")


def check_leaf(img):
    return True, 0.004


def reconstruct(img):
    return np.full((128, 128, 3), 128, "uint8")


def heal(img, disease=GAN_DISEASES[0]):
    return np.zeros((128, 128, 3), "uint8")


def show_disease(img, disease=GAN_DISEASES[0]):
    return np.full((128, 128, 3), 255, "uint8")


def available_diseases():
    return list(GAN_DISEASES)
