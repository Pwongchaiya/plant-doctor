# AI usage

Log every prompt: tool, purpose, prompt summary, what was kept, what was changed or verified.

## Shared

| Tool | Purpose | Prompt summary | Kept | Changed or verified |
|---|---|---|---|---|
| Claude Code | Project skeleton | Create the repo layout from the project plan, with no models built | | |

## Phakphoom Wongchaiya (CNN)

| Tool | Purpose | Prompt summary | Kept | Changed or verified |
|---|---|---|---|---|
| Claude Code | Data scripts | Guide me through the download and split scripts | `download_data.py`, `make_splits.py` | Checked that no `leaf_id` is in two splits |
| Claude Code | Care tips | I used AI to find tips for each class in university extension sources and to write them in short form | `care_tips.py` | The README lists the sources. Not every tip is checked against its source page |
| Claude Code | System docs and site | Write the design pages and publish them on GitHub Pages | `systems-doc/`, `pages.yml` | Fixed old settings and false claims. A script checks the links |
| Claude Code, Gemini | First HTML pages | Build one page for engineers and one story page. Ask Gemini for a critique | First walkthrough and story page | Replaced both pages later. Gemini found 15 problems |
| Claude Code | Technical walkthrough | Redesign the page for engineers. Use a different agent for the audit | `technical-walkthrough.html` | I approved the plan. Fixed 7 audit findings |
| Claude Code | Product story | Build a story page that scrolls sideways, with drawn tomato leaves and animation. Use separate agents to plan, build and audit | `product-story.html` | I rejected the vertical version, and I approved the leaves, the movement and the plan. Two audits led to 15 fixes. Phones, Safari and Firefox are not tested |


## Daniel Rice (NLP)

| Tool | Purpose | Prompt summary | Kept | Changed or verified |
|---|---|---|---|---|
| Claude (claude.ai) | Project plan | Detailed plan, payload contracts, data sources | Plan structure, contracts | Team adapted it in systems-doc |
| Claude (claude.ai) | NLP training text | Write gardener-style symptom descriptions for all 10 classes, train only | 236 sentences in `paraphrases.csv` | Checked labels against extension pages; a grouped held-out part became val/test after the human set was dropped |
| Claude (claude.ai) | NLP code | `nlp_model.py`, `build_text_data.py` (PlantWild cleaning, splits) | Both files | Ran the contract test; inspected cleaned prompts |
| Claude Code | NLP environment, data and training | Set up the Python 3.11 env, build the splits, download GloVe, train the baseline, run the contract tests | Splits, `models/nlp/nlp.keras` | Checked that no cleaned PlantWild prompt keeps a disease name; checked that the LSTM respects the padding mask despite a Keras warning; NLP contract test passes |
| Claude Code | NLP notebook | Build `notebooks/02_nlp.ipynb` as an experiment record: 12-run sweep, final model, test evaluation by source, leakage check, limitations | Notebook, `outputs/nlp/` | Executed top to bottom; the final retrain reproduces its sweep row exactly; checked the confusion matrix |
| Claude Code | Forum test text (abandoned) | Find Ask Extension threads with expert-confirmed diagnoses to use as human-written test text | Nothing | Site rate-limited the fetches, and most expert answers named two or three diseases. Dropped |
| Claude Code | NLP evaluation split | Hold out val/test from the machine-written text without near-duplicate leakage | Grouped split in `build_text_data.py` (TF-IDF cosine ≥ 0.75, `StratifiedGroupKFold`) | Threshold chosen on split balance and leakage before training; checked no val/test sentence is above 0.75 similarity to a same-class train sentence |
| Claude Code | NLP docs | Update `3-nlp.md`, answer open questions 2, 3 and 11, add NLP results to `REPORT.md` | Doc changes | Numbers copied from `outputs/nlp/sweep.csv` and `report.txt`; test labelled as machine-written, not human |

## Daniel Merced (CycleGAN)
| Claude Code | Result review and fixes | Review the run; fix epoch logging; measure artifacts; add a median filter to `heal` | Logging fix, filter, artifact findings | Checked noise levels and CNN labels on the saved grids |

## Mohiveer Kahlon (Autoencoder)

| Tool | Purpose | Prompt summary | Kept | Changed or verified |
|---|---|---|---|---|
| Claude Code | Experiment scaffolding | Set up the sweep loops, plots and threshold maths in the notebook | Sweep table, error histogram, latent plot | Ran it on a Colab L4; checked each experiment produced output |
| Claude Code | Anomaly set | Build the seven damaged-photo kinds and the non-leaf group | Damage functions, group table | Rejected upscaled 32×32 non-leaf photos for Imagenette; checked each kind still looks damaged at 128×128 |
| Claude Code | Result review and fixes | Review the run; explain why damaged leaves pass the gate; add a lower bound; strip the optimizer from `ae.keras` | Two-sided threshold, 39 MB model | Checked the blur error against the leaf mean in `anomaly_groups.csv` |
