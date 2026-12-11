# NLP

- **Job:** turn a typed symptom description into probabilities for the 10 tomato classes.
- **Owner:** Daniel Rice.
- **Status:** Planned. `src/nlp_model.py` is a stub, so the commands on this page work only after it is implemented.

**Next:** [Fusion](4-fusion.md) | [System overview](0-overview.md) | [Glossary](README.md#glossary)

## Diagram

This is the bidirectional LSTM with the default settings. The final settings depend on the experiments.

```mermaid
flowchart TD
    text[/"Symptom text"/]
    empty{"Empty or only whitespace?"}
    uniform["Return 0.1 for every class<br/>the model does not run"]
    batch["Add batch dimension"]

    subgraph model["Keras model: models/nlp/nlp.keras"]
        vec["TextVectorization<br/>lowercase, remove punctuation, split into words<br/>cut or pad to 40 tokens"]
        emb["Embedding, 100 values per token<br/>padding is masked"]
        lstm["Bidirectional LSTM<br/>64 units in each direction"]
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
    vec -- "(1, 40) int64, 0 to 4999" --> emb
    emb -- "(1, 40, 100) float32, any value" --> lstm
    lstm -- "(1, 128) float32, -1 to 1" --> dense1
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
- The vocabulary holds at most 5,000 entries. Entry 0 is padding, and entry 1 stands for every unknown word.

These sizes depend on the settings of the LSTM layer:

| Setting | LSTM output for one description |
|---|---|
| Bidirectional, 64 units (default) | `(1, 128)`: 64 values from each direction |
| One direction, 64 units | `(1, 64)` |
| Bidirectional, `units` | `(1, 2 * units)` |
| One direction, `units` | `(1, units)` |

The model input and the return value keep the same shape in every case.

### Files

| File | Written by | Used for |
|---|---|---|
| `data/raw/text/` | Daniel Rice | Source text, before the splits. File names are TBD |
| `data/raw/glove.6B.100d.txt` | Downloaded by hand | Pretrained word vectors for the GloVe experiment. Not committed |
| `data/processed/text_{train,val,test}.csv` | Daniel Rice | Training and evaluation. Columns: `text,label,source` |
| `models/nlp/nlp.keras` | Daniel Rice | The vectorizer and weights that `predict_text` loads. Input `(None, 1)` string, output `(None, 10)` softmax |
| `outputs/nlp/sweep.csv` | Daniel Rice | One row for each experiment |
| `outputs/nlp/report.txt` | Daniel Rice | Precision, recall and F1 on the test split |
| `outputs/nlp/sample_predictions.md` | Daniel Rice | 10 test descriptions with the true and predicted classes |

`outputs/nlp/` also holds the confusion matrix, the training curves and a text dump of `model.summary()`. Their file names are TBD.

In the CSV files, `label` is an integer from 0 to 9. `source` is `real` or `paraphrase`. The value for GPT-generated text that is not a paraphrase is TBD.

Each split accepts only some kinds of text:

| Kind of text | Amount | `train` | `val` and `test` |
|---|---|---|---|
| GPT-generated prompts from PlantWild | 50 for each class that PlantWild covers | Yes | Never |
| Paraphrases, by hand or AI-generated | TBD | Yes | Never |
| Other hand-written text, for classes without PlantWild prompts | TBD | Yes | Never |
| The human-written evaluation set, by the team | 150: 15 for each class | Never | Yes |

The exact division of the 150 descriptions between `val` and `test` is an [open decision](0-overview.md#open-decisions).

### Failure behavior

| Situation | Result |
|---|---|
| The text is empty or only whitespace | No error. Every class gets 0.1 |
| The text has only punctuation, such as `???` | No error. No token remains, so the model returns the same vector for every such text. It may not be uniform |
| The text has only unknown words | No error. The result depends only on the number of words |
| The text is not about a plant | No error. The model still returns probabilities that sum to 1 |
| The text is longer than 40 tokens | No error and no warning. The model ignores everything after token 40 |
| `models/nlp/nlp.keras` is missing | Loading fails on the first call with real text. There is no fallback |

The NLP model never abstains. [Fusion](4-fusion.md) handles low confidence and disagreement after it.

## How-to

Run every command from the repo root, with the `plant-doctor` environment active.

### Run it alone

1. Put the weights in `models/nlp/nlp.keras`.
2. Replace the example description with your own, then run:

   ```bash
   python -c "import sys; sys.path.insert(0, 'src'); from config import CLASSES; from nlp_model import predict_text; p = predict_text('brown rings on lower leaves'); print(CLASSES[p.argmax()], p.max())"
   ```

The command prints the top class and its probability. With empty text, the probability is 0.1 and the class has no meaning.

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
- **A bidirectional LSTM by default.** One LSTM reads the text from start to end, and the other reads it from end to start. The classifier then sees both summaries. This doubles the LSTM weights, so the team compares it with a single direction.
- **GloVe as an experiment.** The training set is small. GloVe supplies word vectors learned from much more text, and they stay frozen during training. The team compares them with vectors trained from scratch.
- **Human-written validation and test text.** The GPT-generated prompts share one textbook style. A test on more of them could give a score near 100% without showing that the model understands gardeners.
- **A uniform vector for empty text.** The return shape stays the same, and the vector favors no class. The vector does not turn the text off by itself. Fusion uses a separate `text_given` flag to ignore it.

### Limits

- **The final settings are TBD.** The experiments compare 32, 64 and 128 units, one and two directions, and GloVe and scratch embeddings. DistilBERT is an optional comparison only. The LSTM stays the model in the pipeline.
- **The dataset is small.** With 15 human-written descriptions for each class, divided between `val` and `test`, one wrong answer changes a class score a lot.
- **Training and test text differ in style.** The model learns mostly from GPT-generated text, but users type like gardeners. The effect on accuracy is not measured.
- **Some classes may have no GPT-generated prompts.** PlantWild may not cover all 10 classes. A class with no match gets only hand-written and paraphrased training text.
- **Misspelled words can lose their meaning.** The model treats a word outside its vocabulary as unknown.
- **Text with no usable words still counts as text.** For `???`, `text_given` is `True`, so fusion gives weight to a vector that holds no evidence.
- **A high probability is not proof.** The model must divide its probability among the 10 classes, even for a problem that it never saw.
