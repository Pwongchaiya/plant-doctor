"""Write the 70/15/15 train/val/test CSVs, grouped by leaf_id.

Owner: Phakphoom Wongchaiya
"""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from config import DATA_DIR, NUM_CLASSES, SEED

META_PATH = DATA_DIR / "raw" / "plantvillage_meta.csv"
SPLITS_DIR = DATA_DIR / "processed"


def group_split(photos, test_size):
    """Split a photo table in two by leaf_id. Returns (rest, test) tables."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
    rest, test = next(splitter.split(photos, groups=photos["leaf_id"]))
    return photos.iloc[rest], photos.iloc[test]


def check_splits(splits, total):
    """Take a dict of split tables and the photo total. Raise if a split is wrong."""
    all_photos = pd.concat(splits.values())
    leaf_count = sum(split["leaf_id"].nunique() for split in splits.values())

    assert len(all_photos) == total, f"Expected {total} photos, but got {len(all_photos)}"
    assert all_photos["path"].is_unique, "A photo is in two splits"
    assert leaf_count == all_photos["leaf_id"].nunique(), "A leaf_id is in two splits"
    for name, split in splits.items():
        assert split["label"].nunique() == NUM_CLASSES, f"{name} is missing a class"


def main():
    """Read plantvillage_meta.csv and write train.csv, val.csv and test.csv."""
    photos = pd.read_csv(META_PATH)
    rest, test = group_split(photos, 0.15)
    train, val = group_split(rest, 0.15 / 0.85)

    splits = {"train": train, "val": val, "test": test}
    check_splits(splits, len(photos))

    for name, split in splits.items():
        split.to_csv(SPLITS_DIR / f"{name}.csv", index=False)
        print(name, len(split), "images; smallest class:", split["label"].value_counts().min())


if __name__ == "__main__":
    main()
