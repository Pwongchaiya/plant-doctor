# NLP

- **Job:** turn a typed symptom description into probabilities for the 10 tomato classes.
- **Owner:** Daniel Rice.
- **Status:** Built and evaluated. `models/nlp/nlp.keras` passes the contract test. Test accuracy 0.792 and macro-F1 0.794 on **held-out machine-written text**, not human-written text (see [Evaluation split](#evaluation-split)). The experiment record is `notebooks/02_nlp.ipynb`.

**Next:** [Fusion](4-fusion.md) | [System overview](0-overview.md) | [Glossary](README.md#glossary)

## Diagram

This is the final model: a bidirectional LSTM with 128 units in each direction and embeddings trained from scratch. Apart from the number of units, it matches the default settings.

```mermaid
flowchart TD
    text[/"Symptom text"/]
    empty{"Empty or only whitespace?"}
    uniform["Return 0.1 for every class<br/>the model does not run"]
    batch["Add batch dimension"]

    subgraph model["Keras model: models/nlp/nlp.keras"]
        vec["TextVectorization<br/>lowercase, remove punctuation, split into words<br/>cut or pad to 40 tokens"]
        emb["Embedding, 100 values per token<br/>trained from scratch, padding is masked"]
        lstm["Bidirectional LSTM<br/>128 units in each direction"]
        dense1["Dropout 0.4, training only<br/>Dense 64, ReLU"]
        dense2["Dense 10, softmax"]
    end

    first["Remove batch dimension"]
    out[/"p_txt, to fusion"/]

    text -- "str, any length" --> empty
    empty -- "Yes" --> uniform
    uniform -- "(10,) float32, all 0.1" --> out
    empty -- "No: same str" --> batch
    batch -- "(1, 1) string, raw text" --> vec
    vec -- "(1, 40) int64, 0 to 489" --> emb
    emb -- "(1, 40, 100) float32, any value" --> lstm
    lstm -- "(1, 256) float32, -1 to 1" --> dense1
    dense1 -- "(1, 64) float32, 0 or more" --> dense2
    dense2 -- "(1, 10) float32, 0 to 1" --> first
    first -- "(10,) float32, 0 to 1, sums to 1" --> out
```

## Reference

### Functions

| Function | Returns |
|---|---|
| `predict_text(text: str) -> np.ndarray` | Probabilities for one description, in `config.CLASSES` order |

The first call with real text loads the weights. Later calls in the same process reuse them. Empty text does not load the model.

The module also has helpers for training: `load_split`, `to_tensor`, `make_vectorizer`, `glove_matrix`, `build_lstm`, `class_weights` and `train`.

### Inputs and outputs

| Payload | Shape | Type | Values |
|---|---|---|---|
| `text` | - | `str` | Any length. May be empty |
| Model input | `(1, 1)` | string | The raw text |
| Return value | `(10,)` | float32 | Each 0 or more. The sum is 1, within 0.001 |

- Position `i` in the return value is the probability of `config.CLASSES[i]`.
- Empty text, or text with only whitespace, returns 0.1 for every class.
- The vectorizer is a layer inside the saved model. The caller must not lowercase, tokenize or shorten the text.
- The model reads the first 40 tokens and ignores the rest. A token is one word.
- The vocabulary has room for 5,000 entries. The final model uses 490. Entry 0 is padding, and entry 1 stands for every unknown word.

These sizes depend on the settings of the LSTM layer:

| Setting | LSTM output for one description |
|---|---|
| Bidirectional, 64 units (default) | `(1, 128)`: 64 values from each direction |
| Bidirectional, 128 units (final model) | `(1, 256)`: 128 values from each direction |
| One direction, 64 units | `(1, 64)` |
| Bidirectional, `units` | `(1, 2 * units)` |
| One direction, `units` | `(1, units)` |

The model input and the return value keep the same shape in every case.

### Files

| File | Written by | Used for |
|---|---|---|
| `data/raw/text/plantwild_tomato_prompts.json` | Daniel Rice | 50 GPT-3.5 prompts per class for 8 PlantWild v1 tomato classes (Hugging Face `Voxel51/PlantWild`, `samples.json`, field `disease_prompts`). CC BY-NC-ND 4.0 |
| `data/raw/text/paraphrases.csv` | Daniel Rice (AI-written with Claude) | 236 gardener-style descriptions covering all 10 classes. Columns `text,label_name` |
| `data/raw/text/human_eval.csv` | The team | 15 human-written descriptions per class. Columns `text,label_name,author`. Val and test only. **Not written** (see [Evaluation split](#evaluation-split)). If it is added, it replaces the held-out split |
| `src/build_text_data.py` | Daniel Rice | Cleans the PlantWild prompts and writes the three splits |
| `data/raw/glove.6B.100d.txt` | Downloaded by hand from `https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip` | Pretrained word vectors, used by the GloVe runs of the sweep. The final model does not use them. Not committed |
| `data/processed/text_{train,val,test}.csv` | Daniel Rice | Training and evaluation. Columns: `text,label,source` |
| `models/nlp/nlp.keras` | Daniel Rice | The vectorizer and weights that `predict_text` loads. Input `(None, 1)` string, output `(None, 10)` softmax |
| `outputs/nlp/sweep.csv` | Daniel Rice | One row for each experiment |
| `outputs/nlp/report.txt` | Daniel Rice | Precision, recall and F1 on the test split |
| `outputs/nlp/sample_predictions.md` | Daniel Rice | 10 test descriptions with the true and predicted classes |

`outputs/nlp/` also holds `confusion_matrix.png` (test split, rows normalized), `training_curves.png` and `model_summary.txt`. `report.txt` also gives test accuracy for each `source`.

In the CSV files, `label` is an integer from 0 to 9. `source` is `plantwild_gpt` (GPT-3.5 PlantWild prompts), `paraphrase` (AI-written gardener-style text) or `human` (the team's evaluation set).

### Evaluation split

The plan was a team-written evaluation set of 150 descriptions. It was dropped. The team are not tomato experts, so their labels would be no better than AI-written ones, and collecting expert-labelled forum posts was blocked: Ask Extension rate-limited automated reading, and most expert answers name two or three possible diseases.

Without `human_eval.csv`, `build_text_data.py` holds out part of the machine-written text:

1. **Group near duplicates.** GPT wrote PlantWild's 50 prompts per class from one template, and some pairs differ by one word. Within each class, sentences whose TF-IDF cosine similarity (word 1- and 2-grams) is 0.75 or more join one group (`DUP_THRESHOLD`).
2. **Split by group.** `StratifiedGroupKFold` (7 folds, stratified by class, seed 42) puts one fold in `test`, one in `val` and five in `train`. A group never spans two splits.

The threshold was chosen on split balance and leakage only, before training: the largest group has 9 sentences, and no `val` or `test` sentence is more similar than 0.75 to a `train` sentence of its class (`test` median 0.16 for paraphrases, 0.56 for PlantWild).

| Kind of text | `train` | `val` | `test` |
|---|---|---|---|
| GPT-generated PlantWild prompts, disease names removed (350 prompts, 304 after removing exact copies, 7 classes) | 217 | 43 | 44 |
| AI-written paraphrases (236, all 10 classes) | 169 | 34 | 33 |
| Total | 386 | 77 | 77 |

Each class has 5 to 10 sentences in `val` and in `test`.

**What the test score means.** It measures the model on unseen sentences of the same kind it was trained on. It does not measure real gardeners' wording, so it is an upper bound for real use. The held-out paraphrases are the closer proxy, because they are written in a gardener's voice and are not near duplicates of each other.

If `human_eval.csv` is added later, `build_text_data.py` uses it instead: all machine-written text goes to `train`, and the human text is split 7 `val` and 8 `test` per class. It asserts that no human text also appears in `train`.

### Data cleaning

Every PlantWild prompt starts with the disease name. `build_text_data.strip_names` removes disease and pathogen names and the "This disease appears as / causes / presents as" lead-in, so the model learns symptoms. The notebook checks that no cleaned `train` prompt still contains a disease name or "this disease". PlantWild's "tomato leaf" (healthy) prompts are left out, because they describe spots and yellowing.

### Final settings

| Setting | Value |
|---|---|
| Vectorizer | `TextVectorization`, max 5,000 tokens, 40 tokens per input, fitted on `train` only. Vocabulary: 490 entries |
| Embedding | 100 values per token, trained from scratch, padding masked |
| LSTM | Bidirectional, 128 units in each direction, dropout 0.4 |
| Head | Dropout 0.4, Dense 64 ReLU, Dense 10 softmax |
| Training | Adam 1e-3, sparse categorical cross-entropy, balanced class weights, batch 32, at most 60 epochs, early stopping on val loss (patience 8, best weights restored), seed 42. Stopped after 38 epochs, best at epoch 30, about 7 seconds on CPU |
| Parameters | 751,594, all trainable |

The sweep compared 32, 64 and 128 units, one and two directions, and scratch and frozen GloVe embeddings (12 runs, `outputs/nlp/sweep.csv`). This setting had the highest val macro-F1, 0.842 (val accuracy 0.844). The other runs scored 0.737 to 0.829, and one val sentence is worth 1.3 points, so the top runs are close. GloVe did not help: it covers 96.7% of the vocabulary, but the best GloVe run scored 0.828.

### Test results

Held-out machine-written text, 77 sentences (`outputs/nlp/report.txt`):

| Part of the test split | Sentences | Accuracy |
|---|---|---|
| All | 77 | 0.792 (macro-F1 0.794) |
| Paraphrases (gardener style) | 33 | 0.758 |
| PlantWild prompts | 44 | 0.818 |

- **Strong classes:** leaf mold, spider mites, yellow leaf curl virus and healthy (recall 1.00), early blight (0.90), Septoria (0.89).
- **Main confusions:** late blight is predicted as bacterial spot in 5 of 8 cases, because both are described as dark, water-soaked lesions. Target spot is predicted as Septoria in 2 of 5 cases, because both have small brown spots. Bacterial spot is predicted as Septoria in 3 of 9 cases.
- **Weakest class:** bacterial spot, with F1 0.476.

### Failure behavior

| Situation | Result |
|---|---|
| The text is empty or only whitespace | No error. Every class gets 0.1 |
| The text has only punctuation, such as `???` | No error. No token remains, so the model returns the same vector for every such text. It may not be uniform |
| The text has only unknown words | No error. The result depends only on the number of words |
| The text is not about a plant | No error. The model still returns probabilities that sum to 1 |
| The text is longer than 40 tokens | No error and no warning. The model ignores everything after token 40 |
| `models/nlp/nlp.keras` is missing | Loading fails on the first call with real text. There is no fallback |

The NLP model never abstains. [Fusion](4-fusion.md) handles low confidence and disagreement after it. The current weight of the text is 0.4, tuned on `val`.

## How-to

Run every command from the repo root, with the `plant-doctor` environment active.

### Run it alone

The weights are in the repo. Replace the example description with your own, then run:

```bash
python src/nlp_model.py "brown rings on lower leaves"
```

The command prints the top 3 classes and their probabilities. With empty text, the probability is 0.1 and the class has no meaning.

### Test it

```bash
pytest -q tests/test_contracts.py -k nlp
```

The test sends one short description and one empty string. For the description, it checks the output shape, that no value is negative, and that the sum is 1. For the empty string, it checks that every value is 0.1. It does not check whitespace-only text, the dtype, the class order or the accuracy.

### Replace the weights

1. Build the vocabulary (`vectorizer.adapt`) from the `train` split only.
2. Train the new model on the `train` split only.
3. Compare it with the current model on the `val` split. Do not use `test` to choose.
4. Make sure that the vectorizer is a layer inside the model.
5. Make sure that the model takes `(None, 1)` string input.
6. Make sure that the output is `(None, 10)` softmax, in `config.CLASSES` order.
7. Save the model as `models/nlp/nlp.keras`.
8. Restart any running app or notebook, because the old weights stay in memory.
9. Run the contract test.
10. Run the test-split evaluation again, and replace the files in `outputs/nlp/`.
11. Tell Phakphoom Wongchaiya to tune [fusion](4-fusion.md) again on validation data.

Pass text to the model as a TensorFlow string tensor, such as `tf.constant([[text]])`. Keras 3.16 rejects NumPy string arrays with `ValueError: Invalid dtype`.

## Explanation

### Why this design

- **Classification, not text generation.** The model predicts the same 10 classes as the [CNN](2-cnn.md). Fusion can then combine the two vectors, and the team can measure accuracy and F1.
- **The vectorizer is inside the model.** One file holds the vocabulary and the weights, so the two always match.
- **A bidirectional LSTM by default.** One LSTM reads the text from start to end, and the other reads it from end to start. The classifier then sees both summaries. This doubles the LSTM weights, so the team compared it with a single direction. Two directions won at 128 units, by a small margin.
- **GloVe as an experiment.** The training set is small. GloVe supplies word vectors learned from much more text, and they stay frozen during training. The team compared them with vectors trained from scratch, and GloVe did not help.
- **A grouped split instead of human-written test text.** The GPT-generated prompts share one textbook style, and a random split would put near copies of test sentences in `train`. Grouping near duplicates and reporting the paraphrase part separately keeps the score honest about what it measures.
- **A uniform vector for empty text.** The return shape stays the same, and the vector favors no class. The vector does not turn the text off by itself. Fusion uses a separate `text_given` flag to ignore it.

### Limits

- **No human-written test text.** Train, val and test are all machine-written, so the test score is an upper bound for real users, who misspell, ramble and mix symptoms. DistilBERT was not compared.
- **Hyphenated words are merged.** The vectorizer removes punctuation, so "water-soaked" becomes "watersoaked", which GloVe does not know.
- **The dataset is small.** With 5 to 10 test sentences per class, one wrong answer moves a class's recall by 10 to 20 points.
- **Labels are not expert-verified.** PlantWild labels come from the dataset's class names, and paraphrase labels from the AI that wrote them, checked against extension pages.
- **Three classes have no GPT-generated prompts.** PlantWild has no spider mites or target spot, and its healthy prompts are left out. These three classes train on 28 to 30 paraphrases each.
- **The wording can change the answer.** In one test, adding "leaf edges are brown and dry" to a description of ringed spots changed the answer from Early blight to Late blight.
- **Misspelled words can lose their meaning.** The model treats a word outside its vocabulary as unknown.
- **Text with no usable words still counts as text.** For `???`, `text_given` is `True`, so fusion gives weight to a vector that holds no evidence.
- **A high probability is not proof.** The model must divide its probability among the 10 classes, even for a problem that it never saw.
