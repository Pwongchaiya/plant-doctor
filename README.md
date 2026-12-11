# Plant Doctor

Plant Doctor diagnoses tomato leaf disease from a photo and an optional typed description of the symptoms. It then shows an AI-generated "healed" version of the leaf, the warning signs to watch for, and care tips.

**Status:** the data splits, fusion, care tips and pipeline are built. The four models and the app are not, so the pipeline runs only with mock models.

## How it works

| Step | Module | Model | Owner |
|---|---|---|---|
| 1. Reject photos that are not usable leaves | `src/ae_model.py` | Convolutional autoencoder | Mohiveer Kahlon |
| 2. Classify the photo | `src/cnn_model.py` | CNN | Phakphoom Wongchaiya |
| 3. Classify the symptom text | `src/nlp_model.py` | BiLSTM | Daniel Rice |
| 4. Combine both, or abstain if the result is uncertain | `src/fusion.py` | Weighted average | Phakphoom Wongchaiya |
| 5. Show the healed leaf and warning signs | `src/gan_model.py` | CycleGAN | Daniel Merced |

`src/pipeline.py` runs the steps in order, and `app.py` will put a Gradio interface on top.

For the design of each part, see the [system docs](systems-doc/README.md), or read them on the [docs site](https://pwongchaiya.github.io/plant-doctor/).

- [Technical walkthrough](https://pwongchaiya.github.io/plant-doctor/redesign/technical-walkthrough.html): for engineers. Five example cases, step by step.
- [Product story](https://pwongchaiya.github.io/plant-doctor/redesign/product-story.html): for non-technical readers. One leaf, from start to finish.

## Setup

```bash
conda env create -f requirements.yml
conda activate plant-doctor
pytest -q tests/test_preprocess.py
```

Run all commands from the repo root.

## Build your part

1. Read `src/config.py` and `src/contracts.py`. Import from them instead of redefining labels, sizes or types.
2. Implement your module in `src/`. Its docstring names the functions it must expose.
3. Use `src/mocks.py` to stand in for models that are not ready.
4. Before you merge, run your contract test. It fails until your module is implemented.

   ```bash
   pytest -q tests/test_contracts.py -k cnn   # or nlp, ae, gan, pipeline
   ```

5. Log the AI prompts you used in `AI_usage.md`.

## Data

Downloaded image datasets and GloVe vectors are not committed.

| Data | Used for | Source | Location |
|---|---|---|---|
| PlantVillage (color) | CNN, autoencoder, CycleGAN | Hugging Face `mohanty/PlantVillage` | `data/raw/plantvillage/` |
| PlantWild prompts | Text training | Hugging Face `Voxel51/PlantWild` | `data/raw/text/` |
| Team-written descriptions | Text validation and test | Written by the team | `data/raw/text/` |
| PlantDoc | Field-photo test | [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) | `data/raw/plantdoc/` |
| GloVe 6B, 100-d | Text embeddings | Stanford NLP | `data/raw/glove.6B.100d.txt` |

To get the PlantVillage photos, do one of these:

- **Team members:** download `plantvillage_tomato.zip` from the team Google Drive folder, and unzip it into `data/raw/`.
- **Everyone else:** run `python src/download_data.py`. It downloads about 2.2 GB, and keeps the 18,160 tomato photos.

The image splits are already in `data/processed/` as `train.csv`, `val.csv` and `test.csv`. Do not run `src/make_splits.py` again, so that every model uses the same splits.

## Running the system

You can try the pipeline now with mock models. The diagnosis is random:

```bash
PLANT_DOCTOR_MOCK=1 python src/pipeline.py --image leaf.jpg --text "brown rings on lower leaves"
```

In PowerShell, run `$env:PLANT_DOCTOR_MOCK = "1"` first, and leave out the prefix.

These commands will work once the four models and the app are implemented:

```bash
python src/pipeline.py --image leaf.jpg --text "brown rings on lower leaves"
python app.py
```

## Care tip sources

The advice in `src/care_tips.py` is based on these extension-service pages:

| Advice for | Source |
|---|---|
| All plants | University of Minnesota: [Growing tomatoes](https://extension.umn.edu/vegetables/growing-tomatoes), [Raised bed gardens](https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/raised-bed-gardens) and [Tomato leaf spot diseases](https://extension.umn.edu/plant-diseases/tomato-leaf-spot-diseases) |
| Bacterial spot | University of Minnesota: [Bacterial spot of tomato and pepper](https://extension.umn.edu/disease-management/bacterial-spot-tomato-and-pepper) |
| Early blight, Septoria leaf spot, target spot | University of Kentucky: [Tomato "Blight"](https://plantpathology.mgcafe.uky.edu/files/PPFS-VG-38.pdf) |
| Late blight | University of Minnesota: [Late blight](https://extension.umn.edu/disease-management/late-blight). University of Wisconsin: [Late blight](https://hort.extension.wisc.edu/articles/late-blight/) |
| Leaf mold | University of Minnesota: [Tomato leaf mold](https://extension.umn.edu/disease-management/tomato-leaf-mold) |
| Spider mites | University of Minnesota: [Spider mites](https://extension.umn.edu/yard-and-garden-insects/spider-mites) |
| Yellow leaf curl virus | University of Florida: [Management for homeowners](https://ipm.ifas.ufl.edu/agricultural_ipm/tylcv_home_mgmt.shtml). NC State: [Tomato yellow leaf curl virus](https://content.ces.ncsu.edu/tomato-yellow-leaf-curl-virus) |
| Mosaic virus | University of Minnesota: [Tomato viruses](https://extension.umn.edu/disease-management/tomato-viruses). University of Florida: [Tomato mosaic virus](https://blogs.ifas.ufl.edu/stlucieco/2023/03/03/tomato-mosaic-virus-tomv-and-its-management/) |

## Layout

```
data/          raw data, split CSVs and sample inputs
models/        saved weights, one folder per model
notebooks/     one notebook per model, plus the full system
outputs/       metrics, plots and saved results
src/           shared contract, model modules and pipeline
systems-doc/   system documentation
tests/         contract, preprocessing, fusion and pipeline tests
REPORT.md      project report
AI_usage.md    log of AI prompts
```
