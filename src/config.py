"""Single source of truth for paths, labels and image sizes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

# Order matters: index i means the same class in the CNN, NLP and fusion.
CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]
NUM_CLASSES = len(CLASSES)
HEALTHY_IDX = CLASSES.index("Tomato___healthy")

CNN_SIZE = 128  # CNN + AE input
GAN_SIZE = 128  # CycleGAN input/output
SEED = 42
GAN_DISEASES = ["Tomato___Early_blight"]  # add Late_blight / Bacterial_spot if time allows
