# Fusion

- **Job:** combine the photo and text probabilities into one diagnosis, or abstain.
- **Owner:** Everyone. The merge owner is TBD.
- **Status:** Planned. `src/fusion.py` is a stub, so the commands on this page work only after it is implemented.

**Previous:** [CNN](2-cnn.md) and [NLP](3-nlp.md) | **Next:** [CycleGAN](5-cyclegan.md) | [System overview](0-overview.md) | [Glossary](README.md#glossary)

## Diagram

Fusion has no model and no layers. The diagram shows its decision steps. The numbers are untuned placeholders.

```mermaid
flowchart TD
    img[/"p_img, from the CNN"/]
    txt[/"p_txt, from the NLP model"/]
    given{"text_given?"}

    avg["Weighted average<br/>0.7 x p_img + 0.3 x p_txt"]
    only["Use p_img alone"]

    differ{"Different top classes?"}
    strong{"Both top probabilities<br/>above 0.5?"}
    yesConflict["conflict = True"]
    noConflict["conflict = False"]

    low{"Top probability of probs<br/>below 0.55?"}
    abstain(["abstain = True"])
    answer(["abstain = False"])
    out[/"FusionResult, to the pipeline"/]

    img -- "(10,) float32, 0 to 1, sums to 1" --> given
    txt -- "(10,) float32, 0 to 1, sums to 1" --> given
    given -- "True" --> avg
    given -- "False" --> only
    avg -- "probs: (10,) float32, 0 to 1" --> differ
    differ -- "Yes" --> strong
    differ -- "No" --> noConflict
    strong -- "Yes" --> yesConflict
    strong -- "No" --> noConflict
    only -- "probs: (10,) float32, 0 to 1" --> noConflict
    yesConflict --> abstain
    noConflict --> low
    low -- "Yes" --> abstain
    low -- "No" --> answer
    abstain --> out
    answer --> out
```

## Reference

### Functions

| Function | Returns |
|---|---|
| `fuse(p_img, p_txt, text_given) -> dict` | A `FusionResult`: the diagnosis, its confidence, and the abstain and conflict flags |

`fuse` uses four settings:

| Constant | Key in `models/fusion.json` | Placeholder | Meaning |
|---|---|---|---|
| `W_CNN` | `w_cnn` | 0.7 | Weight of `p_img` |
| `W_NLP` | `w_nlp` | 0.3 | Weight of `p_txt` |
| `MIN_CONF` | `min_conf` | 0.55 | Lowest confidence that gives a diagnosis |
| `DISAGREE_GAP` | `disagree_gap` | 0.5 | Limit that both top probabilities must exceed for a conflict |

All four values are untuned placeholders. After tuning, the values in `models/fusion.json` replace them.

The rules are:

- **Average.** With text, `probs = W_CNN * p_img + W_NLP * p_txt`. Without text, `probs` is `p_img`, and the weights are not used.
- **Low confidence.** Fusion abstains if the top value of `probs` is less than `MIN_CONF`. A value equal to `MIN_CONF` passes.
- **Conflict.** `conflict` is `True` only if all of these are true:
  - The user gave text.
  - The top class of `p_img` is different from the top class of `p_txt`.
  - The top probability of `p_img` is greater than `DISAGREE_GAP`.
  - The top probability of `p_txt` is greater than `DISAGREE_GAP`. A value equal to the limit does not count.
- **Abstain.** `abstain` is `True` if the confidence is low, or if there is a conflict, or both.

### Inputs and outputs

| Input | Shape | Type | Values |
|---|---|---|---|
| `p_img` | `(10,)` | float32 | Each 0 or more. The sum is 1, within 0.001 |
| `p_txt` | `(10,)` | float32 | Same as `p_img`. All 0.1 when the text is empty |
| `text_given` | - | `bool` | `False` when the text is empty or only whitespace |

Both vectors use `config.CLASSES` order. The pipeline sets `text_given` to `bool(text.strip())`.

The return value is a dictionary. [`src/contracts.py`](../src/contracts.py) defines its type as `FusionResult`. Every key is always present.

| Key | Type | Value |
|---|---|---|
| `probs` | float32 `(10,)`, sums to 1 | The fused vector |
| `label` | `str`, full class name | Top class of `probs`, even when fusion abstains |
| `confidence` | `float`, 0-1 | Top value of `probs` |
| `abstain` | `bool` | `True` if fusion does not give a diagnosis |
| `conflict` | `bool` | `True` if the two models confidently disagree |
| `cnn_label` | `str`, full class name | Top class of `p_img` |
| `nlp_label` | `str`, or `None` if the user gave no text | Top class of `p_txt` |

**Requirement: `fuse` must convert `conflict` with `bool()`.** The comparison of two NumPy values gives a `numpy.bool_`, not a Python `bool`. The pipeline saves its result with `json.dumps(..., default=str)`, which writes a `numpy.bool_` as the string `"True"` or `"False"`. Code that reads `result.json` would then treat `"False"` as true, because it is a non-empty string.

### Files

| File | Written by | Used for |
|---|---|---|
| `models/fusion.json` | Merge owner | The tuned settings: `w_cnn`, `w_nlp`, `min_conf` and `disagree_gap`, all floats |
| `notebooks/05_full_system.ipynb` | Everyone | Tuning on validation pairs, and the final evaluation on test pairs |

Fusion has no weights file. It writes no files itself. The pipeline saves the result, as the [overview](0-overview.md#final-result-pipelineresult) describes.

### Failure behavior

| Situation | Result |
|---|---|
| The top probability is too low | No error. `abstain` is `True` and `conflict` is `False`, unless the models also conflict |
| The models confidently disagree | No error. `abstain` and `conflict` are both `True` |
| The user gave no text | `nlp_label` is `None` and `conflict` is `False`. The low-confidence rule still applies |
| The text is empty, but `text_given` is `True` | No error, but a wrong result. The uniform vector lowers the confidence, and `nlp_label` is a meaningless class |
| A vector has a batch dimension, `(1, 10)` | The contract does not allow it. Fusion can raise an error |
| A vector contains NaN | No error, but a wrong result. The confidence is NaN, and the low-confidence rule does not catch it |
| `w_cnn` and `w_nlp` do not add up to 1 | No error, but `probs` does not add up to 1, and the confidence is wrong |
| `models/fusion.json` is missing | TBD. The team has not defined whether `fuse` uses the placeholders or raises an error |

For the messages and tips that the user gets, see [When the pipeline stops or abstains](0-overview.md#when-the-pipeline-stops-or-abstains).

## How-to

Run every command from the repo root, with the `plant-doctor` environment active.

### Run it alone

`fuse` needs no trained models. This command uses made-up example vectors, not real model results. Both vectors have the highest value at index 1, `Tomato___Early_blight`.

```bash
python -c "import sys; sys.path.insert(0, 'src'); import numpy as np; from fusion import fuse; a = np.full(10, 0.02, 'float32'); a[1] = 0.82; b = np.full(10, 0.04, 'float32'); b[1] = 0.64; print(fuse(a, b, True))"
```

With the placeholder settings, expect a `confidence` of about 0.766, and `False` for `abstain` and `conflict`.

To see the other paths, change one part of the command:

| Change | Expected result with the placeholder settings |
|---|---|
| `b[1]` to `b[3]` | `conflict` and `abstain` are `True`. The confidence is about 0.586 |
| `True` to `False` | Fusion uses the first vector alone. The confidence is about 0.82, and `nlp_label` is `None` |

### Test it

`fuse` has no contract test of its own. The pipeline test covers it indirectly, so this test depends on `src/pipeline.py` being implemented too. With mock models, it needs no trained weights.

Bash:

```bash
PLANT_DOCTOR_MOCK=1 pytest -q tests/test_contracts.py -k pipeline
```

PowerShell:

```powershell
$env:PLANT_DOCTOR_MOCK = "1"
pytest -q tests/test_contracts.py -k pipeline
Remove-Item Env:PLANT_DOCTOR_MOCK
```

The test runs the pipeline once with a text. It checks that `label` is in `config.CLASSES` and that `confidence` is from 0 to 1. It does not check `abstain`, `conflict`, the weights or the no-text case.

### Tune the weights and abstain limits

Use validation data only. Never use test data to choose a setting.

1. Make sure that the CNN and NLP weights are final.
2. Measure the accuracy of each model on its own validation split.
3. Calculate the weights: `w_cnn = acc_cnn / (acc_cnn + acc_nlp)`, and `w_nlp = 1 - w_cnn`.
4. Pair each validation photo with a validation description of the same class. Include some pairs with different classes, to test the conflict rule.
5. Run the two models on every pair, and keep the probability vectors.
6. Try different values of `w_cnn`, `min_conf` and `disagree_gap` on those vectors. Keep `w_nlp` equal to `1 - w_cnn`.
7. For each setting, record the accuracy, the abstain rate, and the accuracy when fusion does not abstain.
8. Choose one setting. The rule for choosing between accuracy and abstain rate is TBD.
9. Save the values in `models/fusion.json`:

   ```json
   {"w_cnn": 0.7, "w_nlp": 0.3, "min_conf": 0.55, "disagree_gap": 0.5}
   ```

   These numbers are the placeholders. Replace them with your values.
10. Restart any running app or notebook, so that it uses the new values.
11. Run the pipeline test.
12. Evaluate the chosen setting on the test pairs, and do not change it afterwards.
13. State the chosen values in `REPORT.md`.

For the test pairs, each CNN test photo gets a random NLP test description of the same class. For 10% of the photos, the description comes from a different class. The report compares CNN only, NLP only and fused accuracy. It also gives the abstain rate and the accuracy when fusion does not abstain.

The team has not confirmed how to build the validation pairs, or the order of steps 3 to 6. Treat those steps as a proposal.

Tune again when the CNN or NLP weights change.

## Explanation

### Why this design

- **Combine probabilities, not labels.** The full vectors show how sure each model is. Two labels alone cannot show that.
- **A weighted average.** It is simple to explain and has few settings to tune. The more accurate model on validation data gets the larger weight.
- **Ignore `p_txt` when there is no text.** The NLP model returns 0.1 for every class. An average with that vector would lower the confidence for no reason.
- **Abstain on low confidence.** A wrong diagnosis can lead to the wrong treatment. An uncertain result sends the user to the local extension office.
- **Abstain on a confident conflict.** The average can hide a disagreement. In the example above, the photo says Early blight and the text says Leaf Mold. The fused confidence is about 0.586, so the low-confidence rule alone would let it pass.
- **Separate `abstain` and `conflict` flags.** `conflict` shows that the models disagree, and `abstain` shows whether to give a diagnosis.

### Limits

- **The settings are placeholders.** The weights and limits are not tuned or measured yet.
- **Text can turn a diagnosis into an abstention.** With the placeholder settings, a photo probability of 0.75 passes alone. If the text gives that class 0, the fused value is 0.525 and fusion abstains.
- **Confidence is not proof.** Both models can be wrong about the same class with high probabilities. Fusion cannot detect this.
- **The weights are the same for every class.** Fusion does not know that one model may be better at some diseases than the other.
- **Text validation data is small.** It comes from the human-written evaluation set, which also supplies the test split. The exact division is an [open decision](0-overview.md#open-decisions).
- **The pairs are artificial.** The photo and the description show the same class, but they do not describe the same plant.
- **Healthy but uncertain is not decided.** Fusion can abstain when the label is healthy. What the pipeline does next is an [open decision](0-overview.md#open-decisions).
