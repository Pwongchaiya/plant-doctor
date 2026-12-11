"""Combine CNN and NLP probabilities, or abstain.

Owner: Phakphoom Wongchaiya
"""

import json
from functools import lru_cache
from config import CLASSES, MODEL_DIR

SETTINGS_PATH = MODEL_DIR / "fusion.json"
PLACEHOLDERS = {"w_cnn": 0.7, "w_nlp": 0.3, "min_conf": 0.55, "disagree_gap": 0.5}


@lru_cache
def load_settings():
    """Return the tuned settings from fusion.json, or the placeholders if it is missing."""
    if not SETTINGS_PATH.exists():
        print("WARNING: models/fusion.json is missing. Fusion uses untuned placeholders.")
        return PLACEHOLDERS
    return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))


def fuse(p_img, p_txt, text_given):
    """Take two (10,) probability vectors and a bool. Return a FusionResult dict."""
    settings = load_settings()
    probs = p_img
    if text_given:
        probs = settings["w_cnn"] * p_img + settings["w_nlp"] * p_txt

    top = int(probs.argmax())
    conflict = (
        text_given
        and p_img.argmax() != p_txt.argmax()
        and p_img.max() > settings["disagree_gap"]
        and p_txt.max() > settings["disagree_gap"]
    )

    # bool() is needed: json cannot save a numpy bool.
    return {
        "probs": probs,
        "label": CLASSES[top],
        "confidence": float(probs[top]),
        "abstain": bool(conflict or probs[top] < settings["min_conf"]),
        "conflict": bool(conflict),
        "cnn_label": CLASSES[int(p_img.argmax())],
        "nlp_label": CLASSES[int(p_txt.argmax())] if text_given else None,
    }
