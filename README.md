# Plant Doctor

Plant Doctor diagnoses tomato leaf disease from a photo and an optional typed description of the symptoms. It then shows an AI-generated "healed" version of the leaf, the warning signs to watch for, and care tips.

**Status:** project skeleton. The shared contract is in place, but no models are built yet.

## How it works

| Step | Module | Model | Owner |
|---|---|---|---|
| 1. Reject photos that are not usable leaves | `src/ae_model.py` | Convolutional autoencoder | Mohiveer Kahlon |
| 2. Classify the photo | `src/cnn_model.py` | CNN | Phakphoom Wongchaiya |
| 3. Classify the symptom text | `src/nlp_model.py` | BiLSTM | Daniel Rice |
| 4. Combine both, or abstain if the result is uncertain | `src/fusion.py` | Weighted average | Everyone |
| 5. Show the healed leaf and warning signs | `src/gan_model.py` | CycleGAN | Daniel Merced |

`src/pipeline.py` will run the steps in order, and `app.py` will put a Gradio interface on top.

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

These scripts are not written yet. `src/download_data.py` will download PlantVillage, and `src/make_splits.py` will create the splits in `data/processed/`.

## Running the system

These commands will work once the modules are implemented:

```bash
python src/pipeline.py --image leaf.jpg --text "brown rings on lower leaves"
python app.py
```

## Layout

```
data/          raw data, split CSVs and sample inputs
models/        saved weights, one folder per model
notebooks/     one notebook per model, plus the full system
outputs/       metrics, plots and saved results
src/           shared contract, model modules and pipeline
systems-doc/   system documentation
tests/         contract and preprocessing tests
REPORT.md      project report
AI_usage.md    log of AI prompts
```
