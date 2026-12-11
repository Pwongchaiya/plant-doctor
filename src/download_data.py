"""Download the 10 PlantVillage tomato classes and write a metadata CSV with leaf_id.

Owner: Phakphoom Wongchaiya
"""

import pandas as pd
import json
import zipfile
import re
from config import CLASSES, DATA_DIR
from huggingface_hub import hf_hub_download
from pathlib import Path

IMAGES_DIR = DATA_DIR / "raw"/"plantvillage"
REPO = "mohanty/PlantVillage"


def make_folders():
    """Make folders for each class in the dataset."""
    for name in CLASSES:
        (IMAGES_DIR / name).mkdir(parents=True, exist_ok=True)


def download():
    """Download the PlantVillage dataset from Hugging Face Hub."""
    zip_path = hf_hub_download(REPO, "data.zip", repo_type="dataset")
    map_path = hf_hub_download(REPO, "leaf_grouping/leaf-map.json", repo_type="dataset")
    return zip_path, map_path


def get_leaf_id(file_name, class_name, leaf_map):
    """Find the leaf_id for a given file name and class name using the leaf_map."""
    photo = Path(file_name).stem.split("___")[-1].strip().lower()
    photo = photo.replace("_tgs_fl", "_fl")

    for leaf in leaf_map.get(photo, []):
        if class_name in leaf:
            return leaf
        
    photo = re.sub(r"(leaf \d+).*", r"\1", photo)
    return f"unknown_{photo}"


def main():
    """Main function to download the dataset and create metadata CSV."""
    make_folders()
    zip_path, map_path = download()
    leaf_map = json.loads(Path(map_path).read_text(encoding="utf-8"))

    photo_records = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            class_name, file_name = member.split("/")[-2:]

            if (
                not member.startswith("raw/color/") or 
                class_name not in CLASSES 
                or not file_name
            ):
                continue

            path = IMAGES_DIR / class_name / file_name
            path.write_bytes(zf.read(member))

            photo_records.append({
                "path": path.relative_to(DATA_DIR).as_posix(),
                "label": CLASSES.index(class_name),
                "leaf_id": get_leaf_id(file_name, class_name, leaf_map)
            })

    assert len(photo_records) == 18160, f"Expected 18160 images, but got {len(photo_records)}"
    pd.DataFrame(photo_records).to_csv(DATA_DIR / "raw" / "plantvillage_meta.csv", index=False)
    print(len(photo_records), "images downloaded and plantvillage_meta.csv created.")

if __name__ == "__main__":
    main()
