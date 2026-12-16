# System overview

**Status:** Built. All four models are trained, fusion is tuned, and the pipeline and the app run end to end.

This page shows how the parts of Plant Doctor connect. Each component has its own page with the details.

## What the system does

Plant Doctor diagnoses tomato leaf disease from a photo. The user can also type a description of the symptoms.

The system returns:

- a diagnosis from 10 classes: nine diseases and one healthy class
- a confidence value, or a message that the result is uncertain
- for some results, AI-generated images of the healed leaf and of the warning signs
- care tips

It names a disease only when it is confident. An autoencoder rejects unusable photos first, and fusion abstains when the evidence is weak or contradictory.

## Pipeline diagram

```mermaid
flowchart TD
    photo[/"Photo<br/>uint8 RGB (H, W, 3) or file path"/]
    text[/"Symptom text<br/>str, may be empty"/]

    ae["1. Autoencoder<br/>check_leaf, reconstruct"]
    usable{"Usable leaf?"}
    stopLeaf(["STOP<br/>Ask for a clear photo"])

    cnn["2. CNN<br/>predict_image"]
    nlp["3. NLP<br/>predict_text"]
    fusion["4. Fusion<br/>fuse"]
    sure{"Confident result?"}
    abstain(["ABSTAIN<br/>Uncertain, consult your local extension office"])

    label{"Which label?"}
    heal["5a. CycleGAN<br/>heal"]
    warn["5b. CycleGAN<br/>show_disease"]

    general["6. Care tips<br/>general tips only"]
    tips["6. Care tips<br/>class tip and general tips"]
    result[/"PipelineResult"/]

    photo --> ae --> usable
    usable -- "No" --> stopLeaf --> result
    usable -- "Yes: same photo" --> cnn
    text --> nlp
    cnn -- "(10,) float32" --> fusion
    nlp -- "(10,) float32" --> fusion
    fusion -- "FusionResult" --> sure
    sure -- "No" --> abstain --> general --> result
    sure -- "Yes" --> label
    label -- "Early blight, the only<br/>CycleGAN pair" --> heal
    heal -- "healed image" --> warn
    label -- "Healthy: original photo" --> warn
    label -- "Other disease" --> tips
    warn --> tips --> result
```

The numbers give the order in which `pipeline.run` calls the components. The CNN and NLP models do not depend on each other.

An uncertain result gets no images, even when its label is healthy. Only Early blight has a trained CycleGAN pair today.

## Component inputs and outputs

A photo is a uint8 RGB array of shape `(H, W, 3)` with values 0-255, or a file path. Each component resizes the photo itself.

| Component | Question it answers | Input | Output | Feeds |
|---|---|---|---|---|
| [Autoencoder](1-autoencoder.md) | Is this a usable leaf photo? | Photo | `(bool, float)`: usable or not, and the reconstruction error. Also a `(128, 128, 3)` uint8 reconstruction | Stop, or continue to the CNN |
| [CNN](2-cnn.md) | What does the photo show? | Photo | `(10,)` float32 probabilities | Fusion |
| [NLP](3-nlp.md) | What does the text describe? | `str`, may be empty | `(10,)` float32 probabilities | Fusion |
| [Fusion](4-fusion.md) | Do we have a confident answer? | Both vectors, and `text_given` (`bool`) | `FusionResult` | CycleGAN, care tips |
| [CycleGAN](5-cyclegan.md) | What would the leaf look like healed or diseased? | Photo, and the full disease class name | `(128, 128, 3)` uint8 images | App |

Four rules apply to every component:

- **Scaling stays inside a component.** Images enter and leave as uint8, and probability vectors are float32.
- **Vectors follow `config.CLASSES`.** Index `i` is the same class in every vector and CSV file. Everywhere else, a class is its full name, such as `Tomato___Early_blight`.
- **One item in, one item out.** Results have no batch dimension: `(10,)`, not `(1, 10)`.
- **Each model loads once.** A component loads its weights on the first call, from its own folder in `models/`.

For a walkthrough of five example cases, open the [technical walkthrough](https://pwongchaiya.github.io/plant-doctor/redesign/technical-walkthrough.html).

## When the pipeline stops or abstains

| Situation | What happens | What the user gets |
|---|---|---|
| The autoencoder rejects the photo, because the error is too high or too low | The pipeline stops. No other model runs | A request for a clear photo of one whole tomato leaf on a plain background, the reconstruction error and the reconstruction |
| The confidence is too low | Fusion abstains | An "Uncertain" message, a referral to the local extension office, and general care tips |
| The CNN and NLP models confidently disagree | Fusion abstains and sets `conflict` to `True` | The same as for low confidence |

Some situations do not stop the pipeline:

| Situation | What happens |
|---|---|
| The user gives no text | The NLP model returns 0.1 for every class. Fusion uses the CNN vector only |
| The disease has no trained CycleGAN pair | The pipeline skips the images. The diagnosis and tips still appear |
| The leaf is healthy | There is no healed image. The warning image shows what a disease could look like on this leaf |

The limits for "too low" and "confidently disagree" are in [Fusion](4-fusion.md).

When fusion abstains, the pipeline gives general tips only. It does not add the tip for the label.

## Final result (PipelineResult)

`pipeline.run` returns a dictionary. [`src/contracts.py`](../src/contracts.py) defines its type.

| Key | Type | Present when |
|---|---|---|
| `usable_leaf` | `bool` | Always |
| `recon_error` | `float`, 0 or more | Always |
| `reconstruction` | uint8 `(128, 128, 3)` | Always |
| `probs` | float32 `(10,)`, sums to 1 | The photo is usable |
| `label` | `str`, full class name | The photo is usable |
| `confidence` | `float`, 0-1 | The photo is usable |
| `abstain` | `bool` | The photo is usable |
| `conflict` | `bool` | The photo is usable |
| `cnn_label` | `str`, full class name | The photo is usable |
| `nlp_label` | `str`, or `None` if the user gave no text | The photo is usable |
| `tips` | `str` | The photo is usable |
| `healed` | uint8 `(128, 128, 3)` | Fusion did not abstain, and the label has a CycleGAN pair |
| `warning` | uint8 `(128, 128, 3)` | The same case as `healed`, and also for a healthy leaf |

- An optional key is absent when it does not apply. Check with `"healed" in result` or `result.get("healed")`.
- `nlp_label` is the one key whose value can be `None`.
- `label` is present even when fusion abstains. Check `abstain` before you show it as a diagnosis.
- The healthy-leaf `warning` needs at least one trained CycleGAN pair.

With `save=True`, which is the default, the pipeline writes to `outputs/system/<timestamp>/`. The app uses the default, so it saves every accepted photo's result. The folder holds `result.json` and one PNG for each image. `result.json` leaves out the images and `probs`. The pipeline returns a rejected photo's result before this step, so it saves nothing for that photo.

## App and care tips

**App.** `app.py` is a Gradio page on top of `pipeline.run`. It takes a photo and an optional description. It contains no model logic. If the user adds no photo, the app shows an error message.

| App output | Source |
|---|---|
| Request for a clear photo, with the reconstruction error | `usable_leaf`, `recon_error` |
| Diagnosis and confidence, or the "Uncertain" message with a referral to the local extension office | `label`, `confidence`, `abstain` |
| What the photo says and what the text says | `cnn_label`, `nlp_label` |
| Reconstruction | `reconstruction` |
| "AI-generated illustration: healthy target" | `healed` |
| "AI-generated illustration: if it persists" | `warning` |
| Care tips | `tips` |

Only the app turns class names into display names. For example, it shows `Tomato___Early_blight` as "Early blight".

**Care tips.** `src/care_tips.py` holds fixed advice text. AI wrote it, based on the extension-service pages listed in the README. `TIPS` has one entry for each class, and `GENERAL` applies to every plant. A confident result gets both. An uncertain result gets `GENERAL` only.

## Results and limits

On the 2,748 test pairs, the fused accuracy is 0.942, against 0.934 for the CNN alone. Fusion abstains on 10.2% of the pairs, and its accuracy on the others is 0.978. See [Fusion results](4-fusion.md#results). These scores do not include the autoencoder check.

- **The photos are lab photos.** The CNN gets only 0.482 on garden photos. See [CNN limits](2-cnn.md#limits).
- **The text is machine-written.** See [NLP limits](3-nlp.md#limits).
- **The photo check makes mistakes.** It rejects some good close-ups and accepts most dark photos. See [Autoencoder limits](1-autoencoder.md#limits).
- **The warning image can be weak.** See [CycleGAN limits](5-cyclegan.md#limits).

## Open decisions

Every design question now has an answer. [Open questions](6-open-questions.md) keeps the record.
