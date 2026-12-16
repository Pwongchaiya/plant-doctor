# Plant Doctor system docs

These pages show how the parts of Plant Doctor fit together. They are for the four people who build it. They describe the design, the final settings and the main results. `REPORT.md` has the full results.

## Contents

| Page | What it covers |
|---|---|
| [System overview](0-overview.md) | The full pipeline and the final result |
| [Autoencoder](1-autoencoder.md) | Step 1. Is this a usable leaf photo? |
| [CNN](2-cnn.md) | Step 2. From a photo to 10 class probabilities |
| [NLP](3-nlp.md) | Step 3. From symptom text to 10 class probabilities |
| [Fusion](4-fusion.md) | Step 4. Combine both vectors, or abstain |
| [CycleGAN](5-cyclegan.md) | Step 5. Healed and warning images |
| [Technical walkthrough](https://pwongchaiya.github.io/plant-doctor/redesign/technical-walkthrough.html) | For engineers: five example cases, and the data, layers, failures and limits of each step. |
| [Product story](https://pwongchaiya.github.io/plant-doctor/redesign/product-story.html) | For non-technical readers: one leaf, from start to finish. |
| [Open questions](6-open-questions.md) | Temporary. The design questions and their answers |

Step 6, care tips, is in the [overview](0-overview.md#app-and-care-tips).

## Reading order

1. Read the [System overview](0-overview.md).
2. Open the [technical walkthrough](https://pwongchaiya.github.io/plant-doctor/redesign/technical-walkthrough.html) and step through the five cases.
3. Read the page for your own component.
4. Read the pages that yours connects to. The "Previous" and "Next" links at the top of each component page show them.

If you work on `pipeline.py` or `app.py`, read all the pages in number order.

Each component page has the same three parts:

| Part | Use it to |
|---|---|
| Reference | Look up functions, shapes, files and failures |
| How-to | Run, test or change the component |
| Explanation | Learn the reasons for the design, and its limits |

## Build status

Every part is built, and the trained weights are in `models/`.

| Part | Files | Owner | Status |
|---|---|---|---|
| Shared code | `src/config.py`, `src/contracts.py`, `src/preprocess.py`, `src/mocks.py` | Shared | Built |
| Data and split scripts | `src/download_data.py`, `src/make_splits.py` | Phakphoom Wongchaiya | Built |
| Autoencoder | `src/ae_model.py`, `src/make_ae_anomalies.py` | Mohiveer Kahlon | Built and trained |
| CNN | `src/cnn_model.py` | Phakphoom Wongchaiya | Built and trained |
| NLP | `src/nlp_model.py`, `src/build_text_data.py` | Daniel Rice | Built and trained |
| Fusion | `src/fusion.py` | Phakphoom Wongchaiya | Built and tuned |
| CycleGAN | `src/gan_model.py` | Daniel Merced | Built, trained for Early blight only |
| Care tips and pipeline | `src/care_tips.py`, `src/pipeline.py` | Phakphoom Wongchaiya | Built |
| App | `app.py` | Phakphoom Wongchaiya | Built |

The contract tests in `tests/test_contracts.py` check every part.

When you change a part, update its page.

## Glossary

| Term | Meaning | See |
|---|---|---|
| Abstain | Fusion gives no diagnosis, because the confidence is too low or there is a conflict | [Fusion](4-fusion.md) |
| Abstain rate | The percentage of cases in which fusion abstains | [Fusion](4-fusion.md) |
| Anomaly set | Non-leaf images and degraded leaf photos. It is used only to evaluate the autoencoder | [Autoencoder](1-autoencoder.md) |
| Augmentation | Random changes to training photos, such as flips, rotations and zooms | [CNN](2-cnn.md) |
| Autoencoder | A model that compresses a photo and then rebuilds it. The system uses it to reject unusable photos | [Autoencoder](1-autoencoder.md) |
| Batch dimension | An extra first dimension that holds the number of items, as in `(1, 10)`. Public functions do not return it | [Overview](0-overview.md#component-inputs-and-outputs) |
| Bidirectional LSTM | Two LSTMs. One reads the text from start to end, and the other reads it from end to start | [NLP](3-nlp.md) |
| Class | One of the 10 entries in `config.CLASSES`: nine diseases and one healthy class | [Overview](0-overview.md#component-inputs-and-outputs) |
| CNN | Convolutional neural network. The model that turns a photo into 10 class probabilities | [CNN](2-cnn.md) |
| Confidence | The highest value in the fused vector, from 0 to 1 | [Fusion](4-fusion.md) |
| Conflict | The two models have different top classes, and both top probabilities are above `DISAGREE_GAP` | [Fusion](4-fusion.md) |
| Contract test | A test of the shapes and value ranges that a component returns. It does not measure accuracy | [Overview](0-overview.md#component-inputs-and-outputs) |
| Cycle loss | A training penalty when an image that goes through both generators does not come back close to the original | [CycleGAN](5-cyclegan.md) |
| CycleGAN | A model that learns to change images from one set into another, without matching photos of the same leaf | [CycleGAN](5-cyclegan.md) |
| CycleGAN pair | The two trained generators, `G` and `F`, for one disease | [CycleGAN](5-cyclegan.md) |
| Denoising autoencoder | An autoencoder that gets a noisy photo in training and learns to rebuild the clean one | [Autoencoder](1-autoencoder.md) |
| Discriminator | A model used only in CycleGAN training. It learns to tell real photos from generated ones | [CycleGAN](5-cyclegan.md) |
| Disease | Any of the nine classes that are not healthy. In these docs, that includes spider mites, which are pests | [Overview](0-overview.md#what-the-system-does) |
| Disease slug | The folder name for a disease: the part of the class name after `___`, in lower case | [CycleGAN](5-cyclegan.md#files) |
| Display name | A readable class name, such as "Early blight". Only the app makes display names | [Overview](0-overview.md#app-and-care-tips) |
| DistilBERT | A pretrained language model. It was an optional comparison for the LSTM. The team did not run it | [NLP](3-nlp.md) |
| Embedding | A list of numbers that represents one token. Here it has 100 values | [NLP](3-nlp.md) |
| Encoder, decoder | The two halves of the autoencoder. The encoder compresses the photo, and the decoder rebuilds it | [Autoencoder](1-autoencoder.md) |
| Field photo | A photo taken where the plant grows, as in PlantDoc. PlantVillage photos come from a lab | [CNN](2-cnn.md#limits) |
| Fused vector | The probability vector that fusion returns as `probs`. Without text, it is the CNN vector | [Fusion](4-fusion.md) |
| Fusion | The step that combines the CNN and NLP vectors into one result, or abstains | [Fusion](4-fusion.md) |
| `G`, `F` | The two generators for one disease. `G` heals the leaf, and `F` shows the disease | [CycleGAN](5-cyclegan.md) |
| Generator | A model that takes an image and returns a changed image | [CycleGAN](5-cyclegan.md) |
| GloVe | Word vectors already trained on a large amount of text. The sweep compared them with vectors trained from scratch. The final model does not use them | [NLP](3-nlp.md) |
| Grad-CAM | A method that makes a heatmap of where the CNN looked | [CNN](2-cnn.md) |
| Grouped split | A split that keeps each group of near duplicates on one side, so no near copy of a test sentence is in `train` | [NLP](3-nlp.md#evaluation-split) |
| Healed image | The output of `heal`: an AI-generated illustration of the leaf without the disease | [CycleGAN](5-cyclegan.md) |
| Human-written evaluation set | The planned 150 team-written descriptions for validation and test. Dropped, because the team are not tomato experts. If `human_eval.csv` is added, `build_text_data.py` still uses it | [NLP](3-nlp.md#evaluation-split) |
| Instance normalization | A layer that rescales the values of each image separately. The diagrams call it InstanceNorm | [CycleGAN](5-cyclegan.md) |
| Label | The top class of the fused vector, as a full class name. In the split CSV files, `label` is the class index instead | [Fusion](4-fusion.md) |
| Latent vector | The small list of numbers between the encoder and the decoder. The final length is 256 | [Autoencoder](1-autoencoder.md) |
| LSTM | Long short-term memory. A layer that reads tokens in order | [NLP](3-nlp.md) |
| Mock | A fake model that returns values with the correct shape and type. Use mocks before the real models are ready | [Fusion](4-fusion.md#test-it) |
| Mode collapse | A training failure in which a generator gives similar output for every photo | [CycleGAN](5-cyclegan.md#limits) |
| Near duplicate | Two sentences of the same class whose TF-IDF cosine similarity is 0.75 or more. Many PlantWild prompts are near duplicates | [NLP](3-nlp.md#evaluation-split) |
| Normal leaf | A tomato leaf photo from any of the 10 classes, healthy or diseased. The opposite of an anomaly | [Autoencoder](1-autoencoder.md) |
| Padding, mask | Padding fills a short text up to 40 tokens. The mask tells the LSTM to ignore it | [NLP](3-nlp.md) |
| Paraphrase | A gardener-style description written by AI. Most go to training. A held-out part is used for validation and test | [NLP](3-nlp.md#files) |
| Percentile | The 99th percentile is the value that 99% of the validation errors do not exceed. It gives the high limit, and the 1st percentile gives the low limit | [Autoencoder](1-autoencoder.md#set-the-threshold) |
| Placeholder | An untuned value. Fusion has four, and uses them only if `models/fusion.json` is missing | [Fusion](4-fusion.md) |
| PlantDoc | A public set of field photos, used to train and test the CNN | [CNN](2-cnn.md#limits) |
| PlantVillage | The public set of lab photos that the image models train on | [CNN](2-cnn.md) |
| PlantWild | The public dataset that supplies the GPT-generated prompts | [NLP](3-nlp.md#files) |
| Probability vector | 10 float32 values that add up to 1, in `config.CLASSES` order. `p_img` comes from the CNN, and `p_txt` comes from the NLP model | [Overview](0-overview.md#component-inputs-and-outputs) |
| Reconstruction | The photo as the autoencoder rebuilds it | [Autoencoder](1-autoencoder.md) |
| Reconstruction error | The mean squared error between the photo and its reconstruction, on the 0 to 1 scale | [Autoencoder](1-autoencoder.md) |
| Residual block | A group of layers whose input is added to its output | [CycleGAN](5-cyclegan.md) |
| ROC AUC | A score for how well the reconstruction error separates normal leaves from anomalies. 1 is perfect, and 0.5 is no better than chance | [Autoencoder](1-autoencoder.md#set-the-threshold) |
| Softmax | A final layer whose outputs are 0 or more and add up to 1 | [CNN](2-cnn.md) |
| Split | One of the `train`, `val` (validation) and `test` parts of the data. Image splits keep all photos of one leaf in the same part | [CNN](2-cnn.md#files) |
| Tanh | A function whose output is from -1 to 1. It is the last step of each generator | [CycleGAN](5-cyclegan.md) |
| Test pair | A `test` photo and a `test` description, used to evaluate the full system | [Fusion](4-fusion.md#tune-the-weights-and-abstain-limits) |
| Threshold | A limit for the reconstruction error. `check_leaf` accepts an error from the low limit to the high limit | [Autoencoder](1-autoencoder.md#set-the-threshold) |
| Token | One word of the text, after the vectorizer splits it | [NLP](3-nlp.md) |
| Top class | The class with the highest value in a probability vector. That value is the top probability | [Fusion](4-fusion.md) |
| Transfer learning | Training that starts from a model already trained on other data, such as MobileNetV2 | [CNN](2-cnn.md) |
| t-SNE | A method that draws latent vectors as points on a 2D plot | [Autoencoder](1-autoencoder.md#files) |
| Uncertain | The word that the app shows when fusion abstains | [Overview](0-overview.md#when-the-pipeline-stops-or-abstains) |
| Uniform vector | A probability vector with 0.1 for every class. The NLP model returns it for empty text | [NLP](3-nlp.md) |
| Validation pair | A `val` photo and a `val` description, used to tune fusion | [Fusion](4-fusion.md#tune-the-weights-and-abstain-limits) |
| Vectorizer | The layer that turns text into token numbers. It is saved inside the NLP model | [NLP](3-nlp.md) |
| Vocabulary | The words that the vectorizer knows. The final model has 490 entries | [NLP](3-nlp.md) |
| Warning image | The output of `show_disease`: an AI-generated illustration of the leaf with signs of a disease | [CycleGAN](5-cyclegan.md) |
