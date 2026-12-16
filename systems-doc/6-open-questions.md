# Open questions

**This page is temporary.** Every question now has an answer, and the component pages have the details. This page stays only as a record, and the team can delete it.

[System overview](0-overview.md) | [Glossary](README.md#glossary)

## Questions

"Owner" is the person whose part the question affects most. Write the answer in the last column.

| # | Question | Owner | Answer |
|---|---|---|---|
| 1 | [Who is the merge owner?](#1-merge-owner) | Everyone | Phakphoom Wongchaiya owns the shared files and sets the final fusion values. Anyone can merge pull requests |
| 2 | [Which descriptions can the paraphrase prompt use as examples?](#2-examples-in-the-paraphrase-prompt) | Daniel Rice | No. The paraphrases were written only from extension-service symptom knowledge and the PlantWild prompts, never from the evaluation set. The human evaluation set was later dropped (question 3) |
| 3 | [How do we divide the 150 descriptions between validation and test?](#3-validation-and-test-split-for-text) | Daniel Rice | The team-written set was dropped. Val and test are held out from the machine-written text instead: near-duplicate prompts are grouped, then a class-stratified group split gives 77 val and 77 test sentences (about 14% each). If `human_eval.csv` is ever added, it is split 7 val and 8 test per class |
| 4 | [Which model becomes `cnn.keras`?](#4-final-cnn-model) | Phakphoom Wongchaiya | MobileNetV2, trained on lab and garden photos |
| 5 | [Which resize method does training use?](#5-resize-method-in-training) | Phakphoom Wongchaiya | Pillow for the CNN and the autoencoder. CycleGAN training uses `tf.image.resize` |
| 6 | [What do we use to choose the latent size?](#6-choice-of-latent-size) | Mohiveer Kahlon | Validation error only. The result is 256 |
| 7 | [How do we build validation pairs and tune fusion?](#7-fusion-tuning-steps) | Phakphoom Wongchaiya | Each `val` photo gets a random `val` description of the same class, and about 10% get a different class. Then a grid search, without the accuracy formula |
| 8 | [Which fusion setting is best, and what if `fusion.json` is missing?](#8-fusion-trade-off-and-missing-file) | Phakphoom Wongchaiya | The best accuracy when fusion does not abstain, with at most 10% abstentions. Missing file: use the placeholders and print a warning |
| 9 | [Does a healthy but uncertain result get a warning image?](#9-healthy-but-uncertain) | Everyone | No. The pipeline skips it |
| 10 | [What if the CycleGAN trains at 64 x 64?](#10-cyclegan-at-64-x-64) | Daniel Merced | Not needed. It trained at 128 x 128 |
| 11 | [What is the `source` value for PlantWild prompts?](#11-source-value-for-plantwild-prompts) | Daniel Rice | `plantwild_gpt`. The other values are `paraphrase` (AI-written text) and `human` (reserved for a team-written evaluation set, which was not written). `real` is not used |
| 12 | [Which keys does `thresholds.json` need?](#12-keys-in-thresholdsjson) | Mohiveer Kahlon | `threshold` is required, and `threshold_low` adds the low limit. `percentile`, `percentile_low` and `val_mse_mean` are records only |

## Details

### 1. Merge owner

- **Question:** who merges `fusion.py`, `care_tips.py`, `pipeline.py` and `app.py`?
- **Why it matters:** the CNN and NLP pages tell their owners to ask this person to tune fusion again. Questions 7 and 8 also wait for this person.
- **Affects:** [Fusion](4-fusion.md), [CNN](2-cnn.md#replace-the-weights), [NLP](3-nlp.md#replace-the-weights)

### 2. Examples in the paraphrase prompt

- **Question:** an AI prompt for paraphrases can include example descriptions. Can those examples come from the human-written evaluation set?
- **Why it matters:** paraphrases go into `train`. If they copy evaluation descriptions, test content reaches the training data, and the test score may look too high.
- **Answer:** no. The paraphrases were written only from extension-service symptom knowledge and the PlantWild prompts, never from the evaluation set. The evaluation set did not exist when they were written.
- **Affects:** [NLP](3-nlp.md#files)

### 3. Validation and test split for text

- **Question:** how many of the 150 human-written descriptions go to `val`, and how many to `test`?
- **Was fixed, now changed:** validation and test were to use only these descriptions.
- **Why it matters:** there are only 15 for each class, so each split is small. Fusion tuning also uses the validation part.
- **Answer:** The team-written set was dropped. Val and test are held out from the machine-written text instead: near-duplicate prompts are grouped, then a class-stratified group split gives 77 val and 77 test sentences (about 14% each). If `human_eval.csv` is ever added, it is split 7 val and 8 test per class. The team are not tomato experts, so their labels would be no better than AI-written ones. See [NLP evaluation split](3-nlp.md#evaluation-split).
- **Affects:** [NLP](3-nlp.md#files), [Fusion](4-fusion.md#limits)

### 4. Final CNN model

- **Question:** does the small CNN or MobileNetV2 become `cnn.keras`?
- **Why it matters:** Grad-CAM reads a layer named `last_conv`, which the MobileNetV2 version does not define.
- **Affects:** [CNN](2-cnn.md#limits)

### 5. Resize method in training

- **Question:** does training keep `tf.image.resize`, or does it use Pillow, as `load_image` does?
- **Why it matters:** the two methods can give different pixels. That can change which photos the autoencoder rejects.
- **Affects:** [CNN](2-cnn.md#limits), [Autoencoder](1-autoencoder.md#limits), [CycleGAN](5-cyclegan.md#limits)

### 6. Choice of latent size

- **Question:** do we choose the latent size by validation error only, or also by ROC AUC on the anomaly set?
- **Why it matters:** the anomaly set is for evaluation only. A choice based on its ROC AUC tunes the model on test data.
- **Affects:** [Autoencoder](1-autoencoder.md#limits)

### 7. Fusion tuning steps

- **Question:** how do we pair `val` photos with `val` descriptions, and how many pairs have different classes? Do we start from the accuracy formula for `w_cnn`, and then tune on the pairs?
- **Why it matters:** the steps on the Fusion page are only a proposal.
- **Affects:** [Fusion](4-fusion.md#tune-the-weights-and-abstain-limits)

### 8. Fusion trade-off and missing file

- **Question:** how much accuracy do we accept in exchange for a lower abstain rate?
- **Question:** if `models/fusion.json` is missing, does `fuse` use the placeholders or raise an error?
- **Why it matters:** without a rule, the choice of settings is a matter of opinion. A silent fallback could hide untuned values.
- **Affects:** [Fusion](4-fusion.md#failure-behavior)

### 9. Healthy but uncertain

- **Question:** fusion can abstain when the label is healthy. Does the pipeline still make the warning image, or skip it?
- **Why it matters:** one view is that abstaining stops the diagnosis, so no image should follow.
- **Affects:** [System overview](0-overview.md#when-the-pipeline-stops-or-abstains), [CycleGAN](5-cyclegan.md#diagram), [Technical walkthrough](https://pwongchaiya.github.io/plant-doctor/redesign/technical-walkthrough.html)

### 10. CycleGAN at 64 x 64

- **Question:** training at 64 x 64 is a fallback if 128 x 128 does not give good results. If we use it, does the module enlarge its output to 128 x 128?
- **Why it matters:** `heal` and `show_disease` must return `(128, 128, 3)`. A 64 x 64 image fails the contract test.
- **Affects:** [CycleGAN](5-cyclegan.md#inputs-and-outputs)

### 11. Source value for PlantWild prompts

- **Question:** `source` can be `real` or `paraphrase`. What value do the GPT-generated PlantWild prompts get?
- **Why it matters:** neither value describes them. The column should show which text is GPT-generated.
- **Answer:** `plantwild_gpt`. The other values are `paraphrase` (AI-written text) and `human` (reserved for a team-written evaluation set, which was not written). `real` is not used.
- **Affects:** [NLP](3-nlp.md#files)

### 12. Keys in thresholds.json

- **Question:** does the file need `percentile` and `val_mse_mean`, or only `threshold`?
- **Why it matters:** `check_leaf` uses only `threshold`. The other two would only record how the team set it.
- **Affects:** [Autoencoder](1-autoencoder.md#files)

## When every question has an answer

1. Copy each answer to the pages under "Affects". Replace the "TBD" or the proposal there.
2. Remove the links to this page from [README.md](README.md) and [0-overview.md](0-overview.md#open-decisions).
3. Remove the "Open decisions" section from `0-overview.md`, and the links to it from the other pages.
4. Delete this page.
