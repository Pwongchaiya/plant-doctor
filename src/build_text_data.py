"""Build the NLP train/val/test CSVs from the raw text in data/raw/text/.

Inputs:
    plantwild_tomato_prompts.json  GPT-3.5 prompts from PlantWild v1, keyed by PlantWild class name
    paraphrases.csv                AI-written gardener-style descriptions (text,label_name), train only
    human_eval.csv                 Team-written descriptions (text,label_name,author), val/test only

If human_eval.csv is missing, val and test are held out from the machine-written text instead,
split by near-duplicate group so no near copy of a val/test sentence stays in train.

Outputs: data/processed/text_{train,val,test}.csv with columns text,label,source.
    source is "plantwild_gpt", "paraphrase" or "human".

Run from the repo root: python src/build_text_data.py
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from config import CLASSES, DATA_DIR, SEED

RAW = DATA_DIR / "raw" / "text"
OUT = DATA_DIR / "processed"
VAL_PER_CLASS = 7  # of the 15 human descriptions per class; the other 8 go to test
HOLDOUT_FOLDS = 7  # without human text: 1 fold test, 1 fold val, 5 folds train (about 14/14/71%)
DUP_THRESHOLD = 0.75  # TF-IDF cosine at or above this counts as a near duplicate

# PlantWild class name -> our class. "tomato leaf" (healthy) is left out on purpose:
# its GPT prompts describe yellowing, spots and wilting, so they would teach the wrong thing.
PLANTWILD_MAP = {
    "tomato bacterial leaf spot": "Tomato___Bacterial_spot",
    "tomato early blight": "Tomato___Early_blight",
    "tomato late blight": "Tomato___Late_blight",
    "tomato leaf mold": "Tomato___Leaf_Mold",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato yellow leaf curl virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato mosaic virus": "Tomato___Tomato_mosaic_virus",
}

# Disease and pathogen names. Every PlantWild prompt starts with the disease name, so a model
# trained on them would learn the name instead of the symptoms. Gardeners rarely type it.
NAME_PATTERNS = [
    r"tomato (bacterial (leaf )?spot|early blight|late blight|leaf mold|septoria leaf spot"
    r"|yellow leaf curl virus|mosaic virus)( \(\w+\))?",
    r"bacterial (leaf )?spot", r"early blight", r"late blight", r"leaf mold",
    r"septoria( leaf spot)?", r"yellow leaf curl virus", r"\btylcv\b", r"\btomv\b",
    r"mosaic virus", r"xanthomonas\w*( \w+)?", r"alternaria( \w+)?", r"phytophthora( \w+)?",
    r"(passalora|cladosporium|fulvia)( \w+)?", r"begomovirus", r"tobamovirus",
]
NAME_RE = re.compile("|".join(NAME_PATTERNS), re.IGNORECASE)


# After the names are replaced, most prompts start "This disease appears as ...". Only the
# PlantWild classes would contain that phrase, so the lead-in is cut and later mentions become "it".
LEAD_RE = re.compile(
    r"^(on tomato (plants|leaves), )?this disease (is |can be )?(typically |often |usually |commonly |"
    r"primarily |mainly |first )?(appears|appear|presents|manifests|shows up|is characterized by|"
    r"is identified by|causes|leads to|results in|produces|is visible as|looks like|can be seen as)"
    r"( itself)?( as| with| by)?\s+", re.IGNORECASE)
INFECTED_RE = re.compile(r"\b(infected|affected) (with|by) this disease\b", re.IGNORECASE)


def strip_names(text):
    """Remove disease and pathogen names, cut the 'This disease appears as' lead-in, tidy spacing."""
    text = NAME_RE.sub("this disease", text)
    text = re.sub(r"\bthis disease(\s+this disease)+", "this disease", text, flags=re.IGNORECASE)
    text = INFECTED_RE.sub("", text)
    text = LEAD_RE.sub("", text.strip())
    text = re.sub(r"\b(this disease|the disease)\b", "it", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).replace(" ,", ",").strip()
    return text[0].upper() + text[1:] if text else text


def load_plantwild():
    """Return a DataFrame of cleaned, de-duplicated PlantWild prompts."""
    prompts = json.loads((RAW / "plantwild_tomato_prompts.json").read_text(encoding="utf-8"))
    rows = [{"text": strip_names(t), "label_name": PLANTWILD_MAP[name]}
            for name, texts in prompts.items() if name in PLANTWILD_MAP for t in texts]
    df = pd.DataFrame(rows).drop_duplicates("text")
    return df.assign(source="plantwild_gpt")


def load_csv(name, source):
    """Read a text,label_name CSV from data/raw/text/, or return None if it does not exist."""
    path = RAW / name
    if not path.exists():
        return None
    df = pd.read_csv(path)
    unknown = set(df.label_name) - set(CLASSES)
    assert not unknown, f"{name} has labels that are not in CLASSES: {unknown}"
    return df[["text", "label_name"]].dropna().drop_duplicates("text").assign(source=source)


def finish(df):
    """Map label names to CLASSES indices and keep the three output columns."""
    return df.assign(label=df.label_name.map(CLASSES.index))[["text", "label", "source"]]


def near_duplicate_groups(df, threshold=DUP_THRESHOLD):
    """Input: DataFrame with text and label_name. Output: int array, one group id per row.
    Rows of the same class whose TF-IDF cosine similarity is at least threshold share a group
    (connected components), so a split by group never puts near copies on both sides."""
    tfidf = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(df.text)
    groups = np.zeros(len(df), dtype=int)
    next_id = 0
    for _, idx in df.groupby("label_name").indices.items():
        similar = cosine_similarity(tfidf[idx]) >= threshold
        n, comp = connected_components(similar, directed=False)
        groups[idx] = comp + next_id
        next_id += n
    return groups


def holdout_split(pool, threshold=DUP_THRESHOLD):
    """Input: the machine-written pool (PlantWild + paraphrases). Output: (train, val, test).
    Grouped, class-stratified split, about 5/7 train, 1/7 val and 1/7 test."""
    pool = pool.reset_index(drop=True)
    groups = near_duplicate_groups(pool, threshold)
    folds = StratifiedGroupKFold(n_splits=HOLDOUT_FOLDS, shuffle=True, random_state=SEED)
    parts = [pool.index[held] for _, held in folds.split(pool, pool.label_name, groups)]
    test, val = pool.loc[parts[0]], pool.loc[parts[1]]
    return pool.drop(test.index.union(val.index)), val, test


def main():
    """Write data/processed/text_{train,val,test}.csv. Prints rows per split and source."""
    pool = pd.concat([load_plantwild(), load_csv("paraphrases.csv", "paraphrase")], ignore_index=True)
    human = load_csv("human_eval.csv", "human")

    if human is None:
        # No human-written set: hold out machine-written text instead. Near-duplicate PlantWild
        # prompts are grouped, so no near copy of a val/test sentence stays in train. Test scores
        # in this mode measure text like the training text, not real users.
        print("NOTE: data/raw/text/human_eval.csv is missing. val and test are HELD-OUT "
              "MACHINE-WRITTEN text (grouped split), not human-written descriptions.")
        train, val, test = holdout_split(pool)
        assert not set(train.text) & (set(val.text) | set(test.text))
    else:
        train = pool
        overlap = set(human.text.str.lower()) & set(train.text.str.lower())
        assert not overlap, f"Human eval text also appears in training data: {list(overlap)[:3]}"
        per_class = human.label_name.value_counts().min()
        val_frac = VAL_PER_CLASS / per_class if per_class >= 2 * VAL_PER_CLASS else 0.5
        val, test = train_test_split(human, train_size=val_frac, stratify=human.label_name,
                                     random_state=SEED)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        finish(part).to_csv(OUT / f"text_{name}.csv", index=False)
        counts = part.groupby("source").size().to_dict()
        print(f"text_{name}.csv: {len(part)} rows {counts}")
    print(train.label_name.value_counts().rename("train rows per class").to_string())


if __name__ == "__main__":
    main()
