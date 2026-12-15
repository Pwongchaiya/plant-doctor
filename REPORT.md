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
- `models/fusion.json` does not exist yet, so `fuse` uses the untuned values: `w_cnn` 0.7, `w_nlp` 0.3, `min_conf` 0.55, `disagree_gap` 0.5 (`src/fusion.py:12`).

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
- `fusion.fuse` combines it with the CNN vector when text is given (`src/fusion.py:28`). The fusion weights are placeholders and must be retuned on val data now that a real NLP model exists.

**Limitations.** No human-written test text. Small test set (5 to 10 sentences per class). Labels are not expert-verified. Three classes have no PlantWild text. Misspelled or unseen words become one "unknown" token. The model never abstains.

### CycleGAN

### Autoencoder

### Full system

## Reflection

### 1. How the models form one application

### 2. Integration challenges

### 3. How the user interacts

### 4. Best-performing component and why

### 5. Limitations and improvements

### 6. Ethics: risks, misuse, safeguards
