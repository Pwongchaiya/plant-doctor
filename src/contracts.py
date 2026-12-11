"""Typed shapes of the payloads passed between modules. Import, don't redefine."""
from typing import NotRequired, TypedDict

import numpy as np

ImageU8 = np.ndarray  # (H, W, 3) uint8 RGB, 0-255
Probs = np.ndarray  # (10,) float32, sums to 1, CLASSES order


class FusionResult(TypedDict):
    probs: Probs
    label: str  # a CLASSES entry
    confidence: float  # probs[argmax], 0-1
    abstain: bool
    conflict: bool  # CNN and NLP confidently disagree
    cnn_label: str
    nlp_label: str | None  # None when no text was given


class PipelineResult(TypedDict):
    usable_leaf: bool
    recon_error: float
    reconstruction: ImageU8  # (128, 128, 3)
    # present only when usable_leaf is True:
    probs: NotRequired[Probs]
    label: NotRequired[str]
    confidence: NotRequired[float]
    abstain: NotRequired[bool]
    conflict: NotRequired[bool]
    cnn_label: NotRequired[str]
    nlp_label: NotRequired[str | None]
    tips: NotRequired[str]
    # present only when a CycleGAN pair exists for the label:
    healed: NotRequired[ImageU8]  # (128, 128, 3)
    # present in the same case, and also for a healthy leaf:
    warning: NotRequired[ImageU8]  # (128, 128, 3)
