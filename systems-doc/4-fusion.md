# Fusion

- **Job:** combine the photo and text probabilities into one diagnosis, or abstain.
- **Owner:** Phakphoom Wongchaiya
- **Status:** Built. The settings are tuned on validation pairs and scored on test pairs. The record is `notebooks/05_full_system.ipynb`.

**Previous:** [CNN](2-cnn.md) and [NLP](3-nlp.md) | **Next:** [CycleGAN](5-cyclegan.md) | [System overview](0-overview.md) | [Glossary](README.md#glossary)

## Diagram

Fusion has no model and no layers. The diagram shows its decision steps. The numbers are the tuned settings.

```mermaid
flowchart TD
    img[/"p_img, from the CNN"/]
    txt[/"p_txt, from the NLP model"/]
    given{"text_given?"}

    avg["Weighted average<br/>0.6 x p_img + 0.4 x p_txt"]
    only["Use p_img alone"]

    differ{"Different top classes?"}
    strong{"Both top probabilities<br/>above 0.9?"}
    yesConflict["conflict = True"]
    noConflict["conflict = False"]

    low{"Top probability of probs<br/>below 0.45?"}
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

| Key in `models/fusion.json` | Tuned value | Placeholder | Meaning |
|---|---|---|---|
| `w_cnn` | 0.6 | 0.7 | Weight of `p_img` |
| `w_nlp` | 0.4 | 0.3 | Weight of `p_txt` |
| `min_conf` | 0.45 | 0.55 | Lowest confidence that gives a diagnosis |
| `disagree_gap` | 0.9 | 0.5 | Limit that both top probabilities must exceed for a conflict |

`fuse` uses the placeholders only if `models/fusion.json` is missing.

The rules are:

- **Average.** With text, `probs = w_cnn * p_img + w_nlp * p_txt`. Without text, `probs` is `p_img`, and the weights are not used.
- **Low confidence.** Fusion abstains if the top value of `probs` is less than `min_conf`. A value equal to `min_conf` passes.
- **Conflict.** `conflict` is `True` only if all of these are true:
  - The user gave text.
  - The top class of `p_img` is different from the top class of `p_txt`.
  - The top probability of `p_img` is greater than `disagree_gap`.
  - The top probability of `p_txt` is greater than `disagree_gap`. A value equal to the limit does not count.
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

**Requirement: `fuse` must convert `conflict` with `bool()`.** The comparison of two NumPy values gives a `numpy.bool_`, not a Python `bool`. The pipeline saves its result with `json.dumps`, which raises an error for a `numpy.bool_`.

### Files

| File | Written by | Used for |
|---|---|---|
| `models/fusion.json` | Phakphoom Wongchaiya | The tuned settings: `w_cnn`, `w_nlp`, `min_conf` and `disagree_gap`, all floats |
| `notebooks/05_full_system.ipynb` | Phakphoom Wongchaiya | Tuning on validation pairs, and the final evaluation on test pairs |

Fusion has no weights file. It writes no files itself. The pipeline saves the result, as the [overview](0-overview.md#final-result-pipelineresult) describes.

### Results

| Pairs | CNN only | NLP only | Fused | Abstain rate | Accuracy when fusion does not abstain |
|---|---|---|---|---|---|
| Validation (2,731) | 0.919 | 0.785 | 0.950 | 9.6% | 0.982 |
| Test (2,748) | 0.934 | 0.745 | 0.942 | 10.2% | 0.978 |

The NLP score is low because about 10% of the descriptions are for a different class on purpose. The scores do not include the autoencoder check.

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
| `models/fusion.json` is missing | No error. `fuse` uses the placeholders and prints a warning |

For the messages and tips that the user gets, see [When the pipeline stops or abstains](0-overview.md#when-the-pipeline-stops-or-abstains).

## How-to

Run every command from the repo root, with the `plant-doctor` environment active.

### Run it alone

`fuse` needs no trained models. This command uses made-up example vectors, not real model results. Both vectors have the highest value at index 1, `Tomato___Early_blight`.

```bash
python -c "import sys; sys.path.insert(0, 'src'); import numpy as np; from fusion import fuse; a = np.full(10, 0.02, 'float32'); a[1] = 0.82; b = np.full(10, 0.04, 'float32'); b[1] = 0.64; print(fuse(a, b, True))"
```

With the tuned settings, expect a `confidence` of about 0.748, and `False` for `abstain` and `conflict`.

To see the other paths, change one part of the command:

| Change | Expected result with the tuned settings |
|---|---|
| `b[1]` to `b[3]` | The top classes differ, but neither model is above 0.9. `conflict` and `abstain` are `False`, and the confidence is about 0.508 |
| `b[1]` to `b[3]`, `0.02` and `0.04` to `0.005`, and `0.82` and `0.64` to `0.955` | Both models are above 0.9. `conflict` and `abstain` are `True`, and the confidence is about 0.575 |
| `True` to `False` | Fusion uses the first vector alone. The confidence is about 0.82, and `nlp_label` is `None` |

### Test it

`tests/test_fusion.py` checks the agree, conflict, no-text and low-confidence cases with the placeholder settings:

```bash
pytest -q tests/test_fusion.py
```

The pipeline contract test covers `fuse` indirectly. With mock models, it needs no trained weights.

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

The contract test checks that `label` is in `config.CLASSES`, that `confidence` is from 0 to 1, and which images the pipeline returns. `tests/test_pipeline.py` covers the no-text and abstain cases, the tips and the saved files.

### Tune the weights and abstain limits

Use validation data only. Never use test data to choose a setting.

1. Make sure that the CNN and NLP weights are final.
2. Open `notebooks/05_full_system.ipynb`, and run Experiment 2. It does steps 3 to 7.
3. Give each validation photo a random validation description of the same class. About 10% of the photos get a description of a different class, to test the conflict rule. The seed is `config.SEED`.
4. Run the two models on every pair, and keep the probability vectors.
5. Try every combination of these values. `w_nlp` is always `1 - w_cnn`.

   | Setting | From | To | Step |
   |---|---|---|---|
   | `w_cnn` | 0.50 | 0.95 | 0.05 |
   | `min_conf` | 0.30 | 0.90 | 0.05 |
   | `disagree_gap` | 0.30 | 0.90 | 0.10 |

6. Keep the settings that abstain on at most 10% of the pairs. From those, choose the one with the best accuracy when fusion does not abstain.
7. Save the values in `models/fusion.json`. The current file is:

   ```json
   {"w_cnn": 0.6, "w_nlp": 0.4, "min_conf": 0.45, "disagree_gap": 0.9}
   ```

8. Restart any running app or notebook, so that it uses the new values.
9. Run the pipeline test.
10. Evaluate the chosen setting on the test pairs, and do not change it afterwards. The test pairs are made in the same way, from the `test` splits.
11. State the chosen values in `REPORT.md` and on this page.

Tune again when the CNN or NLP weights change.

## Explanation

### Why this design

- **Combine probabilities, not labels.** The full vectors show how sure each model is. Two labels alone cannot show that.
- **A weighted average.** It is simple to explain and has few settings to tune. The validation pairs decide the weights. The CNN is more accurate, and it got the larger weight.
- **Ignore `p_txt` when there is no text.** The NLP model returns 0.1 for every class. An average with that vector would lower the confidence for no reason.
- **Abstain on low confidence.** A wrong diagnosis can lead to the wrong treatment. An uncertain result sends the user to the local extension office.
- **Abstain on a confident conflict.** The average can hide a disagreement. In one validation pair, the photo says Early blight and the text says Target spot, and both models are above 0.9. The fused confidence is 0.56, so the low-confidence rule alone would let it pass. This rule caught 68 of the 2,731 validation pairs.
- **Separate `abstain` and `conflict` flags.** `conflict` shows that the models disagree, and `abstain` shows whether to give a diagnosis.

### Limits

- **Some confident answers are wrong.** 45 of the 2,731 validation pairs get a wrong diagnosis without an abstention.
- **Text helps only a little on test data.** It adds 0.031 to the accuracy on validation pairs, but only 0.008 on test pairs.
- **The test abstain rate is just above the target.** It is 10.2%, and the limit for tuning was 10%.
- **Text can turn a diagnosis into an abstention.** With the tuned settings, a photo probability of 0.70 passes alone. If the text gives that class 0, the fused value is 0.42 and fusion abstains.
- **Confidence is not proof.** Both models can be wrong about the same class with high probabilities. Fusion cannot detect this.
- **The weights are the same for every class.** Fusion does not know that one model may be better at some diseases than the other.
- **Text validation data is small and machine-written.** The NLP `val` split is 77 held-out GPT prompts and AI paraphrases, not human text. Pairs built from it are likely cleaner than real use. See [NLP evaluation split](3-nlp.md#evaluation-split).
- **The pairs are artificial.** The photo and the description show the same class, but they do not describe the same plant.
- **Healthy can also be uncertain.** Fusion can abstain when the label is healthy. The pipeline then gives general tips and no warning image.
