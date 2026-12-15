"""Run the full system in order. Set PLANT_DOCTOR_MOCK=1 to use the fake models.

Usage: python src/pipeline.py --image leaf.jpg --text "brown rings on lower leaves"
Owner: Phakphoom Wongchaiya
"""

import argparse
import json
import os
from datetime import datetime
from PIL import Image
from care_tips import GENERAL, TIPS
from config import CLASSES, HEALTHY_IDX, OUTPUT_DIR
from fusion import fuse

if os.environ.get("PLANT_DOCTOR_MOCK") == "1":
    import mocks
    ae_model = cnn_model = nlp_model = gan_model = mocks
else:
    import ae_model
    import cnn_model
    import nlp_model
    import gan_model

IMAGE_KEYS = ("reconstruction", "healed", "warning")


def make_images(image, label):
    """Take a photo and a confident label. Return a dict with the healed and warning images.

    The dict is empty while gan_model is still a stub. Call available_diseases
    directly once the CycleGAN branch is merged.
    """
    diseases = getattr(gan_model, "available_diseases", list)()
    if label in diseases:
        healed = gan_model.heal(image, label)
        return {"healed": healed, "warning": gan_model.show_disease(healed, label)}
    if label == CLASSES[HEALTHY_IDX] and diseases:
        return {"warning": gan_model.show_disease(image, diseases[0])}
    return {}


def get_summary(result):
    """Take a PipelineResult. Return a copy without the images and probs."""
    return {key: value for key, value in result.items() if key not in (*IMAGE_KEYS, "probs")}


def save_result(result):
    """Write a PipelineResult to outputs/system/<timestamp>/ as result.json and PNGs."""
    folder = OUTPUT_DIR / "system" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)

    for key in IMAGE_KEYS:
        if key in result:
            Image.fromarray(result[key]).save(folder / f"{key}.png")

    summary = json.dumps(get_summary(result), indent=2)
    (folder / "result.json").write_text(summary, encoding="utf-8")


def run(image, text="", save=True):
    """Take a photo (uint8 RGB array or path) and symptom text. Return a PipelineResult dict."""
    usable, error = ae_model.check_leaf(image)
    result = {
        "usable_leaf": bool(usable),
        "recon_error": float(error),
        "reconstruction": ae_model.reconstruct(image),
    }
    if not usable:
        return result

    p_img = cnn_model.predict_image(image)
    p_txt = nlp_model.predict_text(text)
    result.update(fuse(p_img, p_txt, bool(text.strip())))

    if result["abstain"]:
        result["tips"] = GENERAL
    else:
        result["tips"] = f"{TIPS[result['label']]} {GENERAL}"
        result.update(make_images(image, result["label"]))

    if save:
        save_result(result)
    return result


def main():
    """Run the pipeline on --image and --text, and print the summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--text", default="")
    args = parser.parse_args()

    print(json.dumps(get_summary(run(args.image, args.text)), indent=2))


if __name__ == "__main__":
    main()
