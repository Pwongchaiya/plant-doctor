# Plant Doctor report

## Results

### CNN

**Overview.** The CNN gives the probability of each of the 10 tomato classes for one leaf photo. We ran 8 experiments and one final comparison. `notebooks/01_cnn.ipynb` has the full record.

**Data**

| Set | Source | Photos | Used for |
|---|---|---|---|
| Lab train / val / test | PlantVillage tomato | 12,681 / 2,731 / 2,748 | Training, model choice, lab test score |
| Garden train | PlantDoc tomato | 522 | Training (Experiment 5 and later) |
| Garden test | PlantDoc tomato | 224 | Garden test score |

- The lab splits are grouped by `leaf_id`, so no leaf is in two splits.
- PlantDoc has no Target spot photos. The garden test has only 1 Spider mites photo.

**Experiments**

| # | Experiment | Result |
|---|---|---|
| 1 | Small CNN from scratch, lab photos | Lab test 0.963 |
| 2 | Kernel size and dropout sweep (9 runs) | Best val 0.971 (kernel 5). Small effect |
| 3 | MobileNetV2 transfer, lab photos | Lab test 0.934. No gain |
| 4 | Both models on all 746 PlantDoc photos | 0.231 and 0.257. Large drop |
| 5 | Garden photos added to training | Garden test 0.455. Largest gain |
| 6 | New recipe (square crop, balanced sampling, phone augmentation, label smoothing) | Fold-1 val 0.467 against 0.476. Kept |
| 7 | Leaf crops | Fold-1 val 0.438. Rejected |
| 8 | ConvNeXtTiny | Fold-1 val 0.410. Rejected |

**Results: original CNN against the shipped model**

Both models are scored on the same lab test and the same garden test. The original CNN saw no garden photos in training.

| Model | Test set | Accuracy | Macro F1 |
|---|---|---|---|
| Original small CNN | Lab (2,748) | 0.963 | 0.959 |
| Shipped MobileNetV2 | Lab (2,748) | 0.934 | 0.916 |
| Original small CNN | Garden (224) | 0.246 | 0.161 |
| Shipped MobileNetV2 | Garden (224) | 0.482 | 0.428 |

The garden test is small. The 95% range for the shipped model's garden accuracy is about 0.42 to 0.55.

**F1 per class**

| Class | Lab: original | Lab: shipped | Garden: original | Garden: shipped |
|---|---|---|---|---|
| Bacterial spot | 0.958 | 0.929 | 0.136 | 0.304 |
| Early blight | 0.904 | 0.864 | 0.229 | 0.492 |
| Late blight | 0.969 | 0.915 | 0.462 | 0.657 |
| Leaf mold | 0.980 | 0.931 | 0.067 | 0.435 |
| Septoria leaf spot | 0.963 | 0.899 | 0.316 | 0.462 |
| Spider mites | 0.946 | 0.910 | 0.000 | 0.000 |
| Target spot | 0.911 | 0.842 | no photos | no photos |
| Yellow leaf curl virus | 0.985 | 0.986 | 0.133 | 0.593 |
| Mosaic virus | 1.000 | 0.908 | 0.105 | 0.240 |
| Healthy | 0.969 | 0.977 | 0.000 | 0.667 |

Full precision and recall: `outputs/cnn/4_final/model_comparison_reports.txt`.

**Confusion matrices**

![Confusion matrices: original CNN and shipped model, on the lab test and the garden test](outputs/cnn/4_final/model_comparison_confusion.png)

Rows are the true class. Columns are the predicted class.

**Findings**

- Lab accuracy does not predict garden accuracy. The original CNN drops from 0.963 to 0.246.
- On garden photos, the original CNN predicts Early blight for 104 of 224 photos (46%). It gets 0 of 19 healthy photos correct.
- Garden photos in training give the largest gain. The recipe, crop and ConvNeXt changes give no gain that fold 1 can measure.
- The shipped model predicts Bacterial spot for Septoria photos on both test sets (16 of 273 lab, 17 of 45 garden). The error comes from the model, not only from garden photos.
- On the lab test, the shipped model predicts Spider mites for 27 of 188 Target spot photos (recall 0.782).
- The weakest garden classes for the shipped model are Mosaic virus (F1 0.240) and Bacterial spot (F1 0.304).

**Trade-off**

| | Original small CNN | Shipped MobileNetV2 | Change |
|---|---|---|---|
| Lab test accuracy | 0.963 | 0.934 | −0.029 |
| Garden test accuracy | 0.246 | 0.482 | +0.236 |
| Garden test macro F1 | 0.161 | 0.428 | +0.267 |
| Parameters | 243,018 | about 2.27 million | about 9× |
| Grad-CAM | Works | Does not work as written | Lost |

We picked MobileNetV2 because users take photos in gardens. The garden gain is about 8 times the lab loss.

**Input and upstream dependencies**

- Input: one uint8 RGB photo `(H, W, 3)`, or a file path. `predict_image` crops the centre square and resizes it to 128×128.
- The CNN runs only when `ae_model.check_leaf` accepts the photo (`src/pipeline.py:59`).
- It uses `preprocess.load_image`, `config.CNN_SIZE` and `config.CLASSES`.
- Training uses the split CSVs from `src/make_splits.py` and the PlantDoc garden photos.

**Output and downstream dependencies**

- Output: a `(10,)` float32 vector that sums to 1, in `config.CLASSES` order.
- `fusion.fuse` takes this vector (`src/pipeline.py:70`). With no symptom text, the CNN vector is the final result.
- With text, `fuse` takes the weighted average with the NLP vector, `w_cnn × p_img + w_nlp × p_txt` (`src/fusion.py:28`).
- `fuse` abstains when the top probability is below `min_conf`, or when both models pass `disagree_gap` but pick different classes (`src/fusion.py:31-44`).
- `models/fusion.json` holds the tuned values: `w_cnn` 0.6, `w_nlp` 0.4, `min_conf` 0.45, `disagree_gap` 0.9. See [Full system](#full-system).

### NLP

**Overview.** The NLP model gives the probability of each of the 10 tomato classes for one typed description of symptoms. It is a bidirectional LSTM with the vectorizer inside the saved model (`models/nlp/nlp.keras`). We ran a 12-run sweep and one test evaluation. `notebooks/02_nlp.ipynb` has the full record.

**Data**

| Set | PlantWild GPT prompts | AI-written paraphrases | Total | Used for |
|---|---|---|---|---|
| Train | 217 | 169 | 386 | Training |
| Val | 43 | 34 | 77 | Model choice |
| Test | 44 | 33 | 77 | Test score |

- PlantWild v1 has GPT-3.5 prompts for 7 of our classes. We remove disease and pathogen names so the model learns symptoms. It has no spider mites or target spot, and its healthy prompts describe disease, so those three classes have paraphrases only.
- **All text is machine-written.** We planned a team-written test set, but none of us are tomato experts, so our labels would be no better than AI-written ones. Collecting expert-labelled forum posts was blocked: the site rate-limited us, and most expert answers named two or three possible diseases.
- **The split is grouped.** GPT wrote PlantWild's prompts from one template, and some differ by one word. We group sentences with TF-IDF cosine similarity of 0.75 or more and split by group, so no near copy of a test sentence is in training.

**Experiments**

| Setting | Values | Result (best val macro-F1) |
|---|---|---|
| Embeddings | Trained from scratch, frozen GloVe 6B.100d | Scratch 0.842, GloVe 0.828. GloVe did not help |
| Direction | One, two | Two directions won, by a small margin |
| LSTM units | 32, 64, 128 | 128 won. No steady trend |

- Val macro-F1 ranged from 0.737 to 0.842 across the 12 runs (`outputs/nlp/sweep.csv`). Each run trained in 3 to 7 seconds on CPU.
- One val sentence is worth 1.3 points, so the top runs are close.

**Final model.** Bidirectional LSTM, 128 units, embeddings trained from scratch, dropout 0.4, Dense 64, Dense 10 softmax. 751,594 parameters.

**Test results** (77 held-out machine-written sentences)

| Part | Sentences | Accuracy |
|---|---|---|
| All | 77 | 0.792 (macro-F1 0.794) |
| Paraphrases (gardener style) | 33 | 0.758 |
| PlantWild prompts | 44 | 0.818 |

- Leaf mold, spider mites, yellow leaf curl virus and healthy were all recalled correctly. Early blight 0.90, Septoria 0.89.
- Late blight is confused with bacterial spot (5 of 8), because both are described as dark, water-soaked lesions. Target spot is confused with Septoria (2 of 5).
- **This is not a score on real users.** Test text is the same kind as the training text, so the score is an upper bound. The paraphrase part, written in a gardener's voice, is the closer proxy.

**Output and downstream dependencies**

- Output: a `(10,)` float32 vector that sums to 1, in `config.CLASSES` order. Empty text returns 0.1 for every class without loading the model.
- `fusion.fuse` combines it with the CNN vector when text is given (`src/fusion.py:28`). The fusion weights are tuned on val data. See [Full system](#full-system).

**Limitations.** No human-written test text. Small test set (5 to 10 sentences per class). Labels are not expert-verified. Three classes have no PlantWild text. Misspelled or unseen words become one "unknown" token. The model never abstains.

### CycleGAN

**Overview.** The CycleGAN draws two pictures after a confident diagnosis of if the user's leaf healed (generator G, Early blight to healthy), and a leaf with the disease (generator F, healthy to Early blight). We have no photos of one leaf both sick and healthy, so the model learns from two unpaired sets of photos. We trained it for Early blight only. We ran a baseline, a 4-run sweep, one final training run and one test evaluation. `notebooks/03_gan.ipynb` has the full record.

**Data**

| Set | Early blight | Healthy | Used for |
|---|---|---|---|
| Train | 679 | 1,077 | Training |
| Val | 169 | 281 | Model choice, sample grids |
| Test | 152 | 233 | Test score (Early blight photos only) |

- The photos are the PlantVillage splits the CNN uses, grouped by `leaf_id`, so no test leaf was seen in training.
- The two sets are shuffled separately and zipped into random pairs. An epoch ends when the Early blight photos run out (679 steps).
- Training photos are resized to 142×142, randomly cropped to 128×128 and randomly flipped. This is the CycleGAN paper's recipe, scaled to our image size.

**How we score it.** There is no correct healed image to compare with, so the shipped CNN is the base of it. On each val or test Early blight photo we measure:

- **Healthy rate:** the share of healed photos the CNN calls healthy. On real Early blight val photos it is 0.006, and on real healthy val photos 0.993.
- **Still Early blight:** the share of healed photos the CNN still calls Early blight.
- **Cycle error:** the mean absolute pixel difference between F(G(x)) and x, on a 0 to 1 scale. Low means G kept the leaf.
- **Change:** the mean absolute pixel difference between G(x) and x. It shows how much G repaints.

**Experiments** (val, 10 epochs per run, Colab T4 GPU)

| Run | Change from baseline | Healthy rate | Cycle error | Change | Minutes |
|---|---|---|---|---|---|
| Baseline | none | 0.905 | 0.049 | 0.106 | 15.5 |
| `cycle_5` | Cycle weight 10 → 5 | 0.965 | 0.051 | 0.101 | 15.5 |
| `lr_1e-4` | Learning rate 2e-4 → 1e-4 | 0.882 | 0.047 | 0.104 | 15.6 |
| `filters_32` | 64 → 32 base filters | 0.710 | 0.048 | 0.101 | 7.2 |
| `identity_0` | Identity weight 0.5 → 0 | 0.692 | 0.054 | 0.119 | 15.2 |
| **Final** | Baseline, 40 epochs | **0.988** | **0.036** | 0.098 | 58.6 |

- No run left any val photo classified as Early blight.
- `cycle_5` scored highest, but its sample grids looked the worst. A lower cycle weight lets G repaint more, which fools the CNN without looking right. We chose on the grids first and the healthy rate second, so we kept the baseline.
- Removing the identity loss gave the lowest healthy rate and the largest change.
- Halving the filters halved the training time but cost about 0.2 of healthy rate.
- A fifth run, resize upsampling instead of transposed convolutions, is in the code (`upsample="resize"`) but was not trained, because we had no GPU time left.

**Final model.** Both generators are ResNet-style. A 7×7 convolution, two stride-2 convolutions (128 to 32 pixels), 6 residual blocks, two transposed convolutions back to 128 pixels, and a tanh output. They use instance normalization and reflection padding. There are 7,841,411 parameters per generator. The two PatchGAN discriminators (2,765,633 parameters each) give a 16×16 grid of real/fake scores. Training uses least-squares adversarial loss, cycle weight 10 and identity weight 5 (0.5 × 10). Each of the four networks has its own Adam optimizer (2e-4, beta_1 0.5) and batch size is 1. The learning rate is constant for 20 epochs, then falls linearly to 0 at epoch 40. Only G and F ship (`models/gan/early_blight/G.keras` and `F.keras`, about 32 MB each).

**Grain and the median filter.** G's raw output has about 2.3 times the high-frequency noise of real photos. The grain is in every sweep run and every saved epoch. CycleGAN is known to hide information about the input in near-invisible patterns, so that F can rebuild the original lesions and pass the cycle loss (Chu et al., 2017). `heal` therefore applies a 3×3 median filter before returning. `heal(..., smoothed=False)` gives the raw output.

**Test results** (152 held-out Early blight photos, scored by the shipped CNN)

| Images | Healthy | Early blight |
|---|---|---|
| Real test photos | 0.000 | 0.849 |
| Healed, raw generator output | 0.987 | 0.000 |
| Healed, median filtered (what the app shows) | 0.789 (120 of 152) | 0.000 |

![Test photo, its filtered healed image, and show_disease of the healed image](outputs/gan/test_example.png)

- The CNN classified no healed image as Early blight, raw or filtered.
- The 32 filtered images not called healthy were labelled Target spot (15), Bacterial spot (6), Mosaic virus (4), Septoria (2), Spider mites (2), Late blight (2) and Leaf mold (1). The filter removes the grain but leaves faint lesion traces on heavily damaged leaves, which the CNN reads as other spot diseases.
- These numbers come from a CPU run (`outputs/gan/healed_test_scores.csv`). The Colab GPU run gave 0.993 raw and 0.855 for the real photos, about one photo different.
- The warning image (F) adds only faint dark spots. It is weaker than the healed image.

**Findings**

- G removes Early blight in the CNN's view: from 0.000 healthy on real test photos to 0.987 after healing.
- The cycle loss keeps the leaf's shape. Val cycle error fell from 0.049 at 10 epochs to 0.036 at 40.
- The healthy rate alone can mislead. The run that scored highest (`cycle_5`) had the worst images.
- The median filter trades CNN score (0.987 to 0.789) for an image without grain. We chose the cleaner image for users.

**Input and upstream dependencies**

- Input: one uint8 RGB photo `(H, W, 3)`, or a file path. `preprocess.load_image` resizes it to 128×128 without cropping, then `preprocess.to_gan_range` scales it to [−1, 1].
- The GAN runs only when the AE accepts the photo and `fusion.fuse` gives a label without abstaining (`src/pipeline.py:72-76`).
- It uses `config.GAN_DISEASES`, `config.GAN_SIZE` and `config.MODEL_DIR`. The shipped CNN is used only to score the GAN in the notebook, not at run time.
- Training uses the split CSVs from `src/make_splits.py`.

**Output and downstream dependencies**

- `heal(image, disease)` and `show_disease(image, disease)` return a `(128, 128, 3)` uint8 image. `available_diseases()` returns the names in `config.GAN_DISEASES` that have a `G.keras` file.
- `pipeline.make_images` calls them (`src/pipeline.py:28-36`). For Early blight it returns `healed` and `warning` (F applied to the healed image). For a healthy leaf it returns `warning` only. For any other label it returns nothing, and the app shows no GAN images.
- `tests/test_contracts.py::test_gan` checks the output shape and type, and that `show_disease` accepts `heal`'s output.

**Limitations.** Only Early blight has a GAN so each disease needs its own pair of generators and about an hour of GPU time. The sweep ran 10 epochs per setting and was scored on val only. The CNN is an imperfect judge (0.849 Early blight recall on real test photos), and "called healthy" does not mean "looks healthy" (see `cycle_5`). The median filter lowers the CNN healthy rate to 0.789. The warning image is faint. Photos are resized to a square without cropping, so wide photos are squashed. All photos are lab photos, and the model was not tested on garden photos. The images are illustrations, not predictions of how a real leaf will recover. This probably results in the subpar performance in testing, can be improved upon with more time.

### Autoencoder

## Overview

The autoencoder decides whether a photo is worth diagnosing, before any other model runs. It is a convolutional autoencoder trained on tomato leaves only, so it rebuilds a leaf well and rebuilds anything else badly. The rebuilding error is the gate. We ran a baseline, three sweeps, a threshold study and one final training run. `notebooks/04_ae.ipynb` has the full record.

## Data

| Set | Source | Photos | Used for |
|---|---|---|---|
| Train | PlantVillage tomato | 12,681 | Training |
| Val | PlantVillage tomato | 2,731 | Model choice, threshold |
| Test | PlantVillage tomato | 2,748 | False-rejection rate |
| Anomalies | Imagenette + damaged test leaves | 503 | Gate evaluation only |

- Training uses all 10 classes, healthy and diseased. A gate trained on healthy leaves alone would reject the photos that most need a diagnosis.
- The anomaly set is 300 non-leaf photographs and 203 real tomato leaves damaged seven ways: out of focus, shaken, too dark, blown out, too close, compression-crushed and half covered. `src/make_ae_anomalies.py` builds it.
- The damaged leaves come from the test split, so the model never saw them clean.
- Nothing in the anomaly set was used to train the model or to place the threshold. It is measured once, at the end.

## How we score it

There is no label saying "this photo is usable", so the signal is the reconstruction error: the mean squared difference between the photo and its rebuild, on a 0 to 1 scale, averaged over all pixels and channels. `ae_model.photo_errors` computes it, and `check_leaf` and the threshold search both call that same function.

## Experiments

Colab L4 GPU, 25-epoch budget per screen, best epoch by val loss.

| # | Experiment | Result |
|---|---|---|
| 1 | Baseline: latent 128, 4 blocks, BatchNorm | Val MSE 0.003983, test 0.003822 |
| 2 | Latent size 32 / 64 / 128 / 256 | 0.006794 / 0.005237 / 0.004223 / 0.003124. Error fell throughout, 256 chosen |
| 3 | 3 vs 4 blocks × BatchNorm on/off | 4 blocks + BatchNorm best at 0.003070, and 9.8M parameters against 17.1M for 3 blocks |
| 4 | Denoising at 0.05 / 0.1 / 0.2 | 0.1 best. Small gain, not shipped |
| 5 | Threshold and anomaly evaluation | ROC AUC 0.738, 49.9% of anomalies caught |
| 6 | Latent space (PCA then t-SNE) | Dark and covered photos cluster outside the leaves |
| 7 | Two-sided threshold | Written, not run |

Three blocks use more parameters than four because each block halves the image. Four blocks leave 16,384 numbers to connect to the latent vector; three leave 32,768, and that connection is where most of the parameters are.

## Final model

Four encoder blocks (32, 64, 128, 256 filters, stride 2, ReLU, BatchNorm), a 256-number latent vector, and a mirrored decoder ending in a sigmoid. 9,775,747 parameters, trained 29 epochs in 9.9 minutes. `models/ae/ae.keras` is 39 MB saved without optimizer state; the encoder half ships separately as `encoder.keras` for the latent plots.

## Threshold

The cutoff is the 99th percentile of the validation leaf errors: **0.00904**. No anomaly is involved, so about 1% of validation leaves sit above it by construction.

## Results

| Measure | Value |
|---|---|
| Test reconstruction MSE | 0.00306 (median 0.00327, max 0.01846 on the baseline) |
| Validation leaves above the threshold | 1.03% (1% by design) |
| Held-out leaves wrongly rejected | 0.47% |
| Anomalies caught | 50.9% |
| ROC AUC | 0.730 |

### Rejection by anomaly group (503 photos, ship model)

| Group | Photos | Mean error | Caught |
|---|---|---|---|
| Non-leaf | 300 | 0.01515 | 77.7% |
| Blown out | 29 | 0.01139 | 62.1% |
| Too close | 29 | 0.00377 | 0.0% |
| Covered | 29 | 0.00236 | 0.0% |
| Crushed | 29 | 0.00216 | 0.0% |
| Shaken | 29 | 0.00106 | 0.0% |
| Dark | 29 | 0.00105 | 0.0% |
| Blurred | 29 | 0.00062 | 0.0% |

For reference, a real leaf averages 0.00319.

## Findings

- The gate works on non-leaf photos (77.7% caught) and fails on damaged leaves (18 of 203 caught, all of them the blown-out ones).
- The reason is the direction of the error. A blurred leaf scores 0.00062 against 0.00319 for a real leaf. A photo holding almost no detail is easier to rebuild than a leaf, so its error lands below the leaves rather than above them, where a one-sided threshold cannot see it. Blown-out photos are the exception because overexposure pushes pixels to pure white, which is far from anything the model trained on.
- The t-SNE plot shows dark and covered photos in tight clusters outside the leaf cloud, so those photos are separable. The weak part is the one-sided test on reconstruction error, not the model.
- Bigger latent vectors rebuilt better across the whole range we tried. 256 was the largest tested, so we did not find where it stops helping. A latent vector wide enough to rebuild anything would destroy the gate.
- Reconstructions keep leaf shape, background and large disease patterns such as the late blight patch and yellow leaf curl's margins. They lose fine speckling such as Septoria's spots. Target spot had the highest mean error of any class.
- Denoising gave a real but small gain (0.003647 against 0.003794 when rebuilding a clean original from a noisy input) and was not shipped.

## The two-sided threshold

Experiment 7 adds a lower bound at the 1st percentile of the validation leaves, so a photo is refused when it rebuilds too badly or suspiciously well. `check_leaf` reads both bounds, and a `thresholds.json` without `threshold_low` keeps the old one-sided behaviour. `models/ae/thresholds.json` now carries `threshold_low` **0.00078**, which is above the blurred group's mean. Experiment 7 itself was not run, so the cost in extra good-leaf refusals is not measured here; the full-system notebook reports that the lower bound rejects many blurred photos and about 3% of strongly darkened ones.

## Input and upstream dependencies

- **Input:** one uint8 RGB photo `(H, W, 3)`, or a file path. `preprocess.load_image` resizes to 128×128 without cropping and scales to [0, 1].
- Nothing runs before it. `pipeline.run` calls `check_leaf` first (`src/pipeline.py:59`).
- It uses `preprocess.load_image`, `config.CNN_SIZE` and `config.MODEL_DIR`. Training uses the split CSVs from `src/make_splits.py`.
- Open question 5 settled on Pillow for resizing, and the notebook's loader calls `load_image`, so the threshold and the live check see the same pixels.

## Output and downstream dependencies

- `check_leaf(img)` returns `(usable, error)`. `reconstruct(img)` returns a `(128, 128, 3)` uint8 image.
- `usable_leaf`, `recon_error` and `reconstruction` are always in the result (`src/pipeline.py:61-63`).
- When the photo is refused the pipeline returns immediately (`src/pipeline.py:65-66`), so the CNN, the NLP model, fusion and the CycleGAN never run. The app shows "Please try another photo" with the error.
- `reconstruct` accepts and rejects nothing. It returns an image for refused photos too, so the user can see what the model made of their photo.
- `tests/test_contracts.py::test_ae` checks the return types and the image shape. `tests/test_ae_anomalies.py` checks that each damage kind still looks damaged at 128×128.

## Limitations

- Six of the seven damage kinds are caught at 0% by the shipped one-sided threshold, and the two-sided fix is not measured in this notebook.
- All training and evaluation photos are PlantVillage lab photos, so the behaviour on garden photos is unknown; the full-system notebook found a sharp close-up of a spotted leaf on a blue background scored 0.032 and was rejected.
- Raising the threshold is not a fix, because non-leaf photos average 0.015 and would pass too.
- The anomaly set has no leaves from other crops, so a healthy maize leaf might score low and pass, and that case is untested.
- The damaged leaves are copies of leaves that also appear clean in the test group, so the two groups are not statistically independent.
- We did not measure whether refusals fall more often on diseased leaves than healthy ones, which matters because diseased leaves are harder to rebuild.
- 256 was the widest latent vector and 4 the deepest model we tried, so neither sweep found its turning point.

### Full system

**Overview.** The full system runs the autoencoder check, the CNN, the NLP model, fusion, the care tips and the CycleGAN in one call. `app.py` shows the result. `notebooks/05_full_system.ipynb` has the full record.

**Data.** No photo has its own description, so we made pairs. Each photo gets a random description of the same disease. About 10% of the photos get a description of a different disease, to test the refusal rule.

**Tuned settings.** We chose the settings on val pairs only. The rule was the best accuracy on answered pairs, with at most 10% refusals.

| Setting | Before | Tuned |
|---|---|---|
| CNN weight / NLP weight | 0.7 / 0.3 | 0.6 / 0.4 |
| Lowest confidence to answer (`min_conf`) | 0.55 | 0.45 |
| Disagreement limit (`disagree_gap`) | 0.5 | 0.9 |
| Refusals on val | 27.1% | 9.6% |

**Results**

| Pairs | CNN only | NLP only | Fused | Refusals | Accuracy when it answers |
|---|---|---|---|---|---|
| Val (2,731) | 0.919 | 0.785 | 0.950 | 9.6% | 0.982 |
| Test (2,748) | 0.934 | 0.745 | 0.942 | 10.2% | 0.978 |

NLP only is low because about 10% of the descriptions are for a different disease.

**The app**

![Plant Doctor app: an Early blight leaf with the diagnosis, the care tips and two AI-generated images](outputs/system/app_early_blight.png)

The photo model says Early blight and the text model says Late blight. The text "dark spot on the bottom center left of the leaf's rib" gives a position but few symptoms. Fusion keeps the correct diagnosis with 56% confidence. Without text, the same photo gets 76%. The two lower images are AI-generated illustrations, not forecasts.

**Findings**

- Text adds 0.031 on val but only 0.008 on test. The CNN does most of the work.
- The system still gives a confident wrong answer for 45 of the 2,731 val pairs.
- A low limit in the autoencoder check now rejects many blurred photos. It misses most dark photos.

**Limitations.** The pairs are artificial, and there are only 77 descriptions in each split. All text is machine-written and all photos are lab photos, so real use will probably score lower. The scores do not include the autoencoder check.

## Reflection

### 1. How the models form one application

Plant Doctor works like a team of specialists. First, the autoencoder checks if the photo looks like a usable leaf. If not, the system stops and asks for another photo. Next, the CNN studies the photo and the NLP model reads the symptoms that the user typed. Each one gives a score to the same 10 classes. Fusion combines the scores, with 60% for the photo and 40% for the text. If the result is too uncertain, the system does not name a disease.

When the system is confident, it adds care tips. For Early blight, the CycleGAN also makes two pictures: a healthy version of the leaf, and a version with signs of the disease. No single model could do all of this alone.

### 2. Integration challenges

Four people built the models separately, so the parts had to fit together.

- **Shared rules:** every model had to use the same class order, image size and data types. We wrote these rules down and tested each model against them.
- **Parts finished at different times:** the pipeline needed the CycleGAN before it was ready. We made the pipeline skip the images for a while, then connected the real model later.
- **Fusion settings:** our first settings were guesses, and the system refused to answer 27.1% of the validation pairs. After tuning, this fell to 9.6%.
- **The input check:** blurred photos passed because they were easy for the autoencoder to rebuild. We added a lower limit, which now stops many of them. The check can still reject a good photo that does not look like our lab photos.

### 3. How the user interacts

The user opens a web page made with Gradio, uploads a photo of one tomato leaf and can type the symptoms. After they click Submit, the app shows the diagnosis, the confidence, what each model said and the care tips. For Early blight, it also shows two pictures that are clearly labeled as AI-generated.

The user can get three main types of answer: a diagnosis, an "uncertain" message or a request for a better photo. For example, we uploaded an Early blight leaf and typed a description that the text model read as Late blight. The app still gave the correct answer, but its confidence fell from 76% to 56%. The pipeline can also run from the command line.

### 4. Best-performing component and why

The CNN was our best classifier. It got 93.4% of the lab test photos right, while the NLP model got 79.2% of its test descriptions right. Fusion raised the photo score only a little, to 94.2%, so the CNN does most of the work.

There are three likely reasons:

- The CNN had 12,681 lab training photos, but the NLP model had only 386 training descriptions.
- The CNN also started from a model that had already learned from many other images.
- The lab photos are easy because each one shows a single leaf on a plain background.

On real garden photos, the CNN got only 48.2% right. It is our best component, but it is not ready to replace an expert.

### 5. Limitations and improvements

- **The input check rejects some good leaf photos.** The autoencoder learned only lab photos: one whole leaf on a plain background. In one test, a sharp close up of a spotted leaf on a blue background got an error of 0.032. The limit is 0.009, so the system rejected it. The CNN alone named it Early blight with 0.75 confidence. A higher limit is not a fix, because non-leaf photos have an average error of 0.015 and would pass too. The improvement is to train the autoencoder on garden photos as well.
- **The system is weak on garden photos.** The CNN gets 0.934 on lab photos but only 0.482 on garden photos. The improvement is to collect more garden photos for all 10 classes.
- **The same leaf may be in training and test.** 4,503 of the 18,160 PlantVillage photos have no leaf information, including all 373 Mosaic virus photos. We treated each one as a separate leaf, so the lab scores may be slightly too high. The improvement is to use photos with known leaf IDs, or to group similar photos before the split.
- **All symptom text is machine-written.** There are only 77 test descriptions. The improvement is to collect descriptions from gardeners and have a plant expert check the labels.
- **Some confident answers are wrong.** 45 of the 2,731 val pairs get a confident wrong diagnosis. The improvement is to show the top two diseases when their scores are close.
- **The text model is sensitive to wording.** In one test, we added "leaf edges are brown and dry" to a description of ringed spots. The answer changed from Early blight to Late blight. The improvement is to train on more varied text.
- **The CycleGAN covers only Early blight.** Other diseases get no images, and the warning image sometimes shows little disease. The improvement is to train one pair of generators for each disease, starting with Late blight.
- **Dark photos pass the input check.** We darkened 200 val photos strongly, and the low limit rejected about 3% of them. The improvement is a simple brightness check before the autoencoder.

### 6. Ethics: risks, misuse, safeguards

A wrong answer from Plant Doctor can cost someone a plant. To see why this matters, imagine the same design used to find skin cancer. No system is free of errors, but there a missed case could cost a life.

**Risks**

- **The input check can reject the wrong photos.** For skin cancer, a badly chosen limit could turn away a photo of a real cancer. Ours rejected a sharp close-up of a spotted leaf because it did not look like our lab photos.
- **Lab results can mislead.** Our CNN got 93.4% right on lab photos but only 48.2% on garden photos. A skin model trained on one type of clean photo, or mostly on one skin tone, could fail the same way on real patients.
- **The text model can be misled by wording.** A patient might write "itchy mole" and leave out that it is growing or bleeding, so the system would miss an important sign. In one of our tests, adding "leaf edges are brown and dry" to a description changed the answer from Early blight to Late blight.
- **A mismatch between the photo and the text can be dangerous.** If a doctor's note is too short, or the model misreads it, the text can disagree with the photo. Fusion can then fail in two ways. It can answer "uncertain", which delays care, or the wrong model can win, which gives a misdiagnosis. We saw a mild version of this: one typed description lowered a correct Early blight answer from 76% to 56% confidence.
- **Fewer refusals also means more risk.** We tuned our system to refuse less often, from 27.1% to 9.6% of validation pairs. That is reasonable for tomatoes. For skin cancer, we would accept more refusals and send those cases to a specialist.
- **Confident answers can be wrong.** This happened for 45 of our 2,731 validation pairs. A gardener could use the wrong treatment or miss a disease that spreads fast, such as Late blight.

**Misuse**

- People could treat the result as an expert's diagnosis.
- They could mistake the CycleGAN images for real photos or a forecast. With skin cancer, a fake "healed" picture could give a patient false hope.
- Someone could use the system on other plants, or even on skin, which it was never trained for.

**Safeguards**

- The autoencoder stops many unusable photos, but not all.
- The system says "uncertain" when confidence is low or the photo and text strongly disagree. It then sends the user to a local extension office.
- The app shows its confidence and what each model said.
- The images are labeled "AI-generated illustration".

These safeguards are enough for a student project about tomatoes, but not for medicine. A medical version would need varied patient data, testing in real clinics, limits chosen to avoid missed cancers, and a doctor making the final decision. When the photo and text disagree, it should show both answers, ask for more detail, and send the case to a specialist.
