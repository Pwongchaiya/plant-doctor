# CNN

- **Job:** turn a leaf photo into probabilities for the 10 tomato classes.
- **Owner:** Phakphoom Wongchaiya.
- **Status:** Planned. `src/cnn_model.py` is a stub, so the commands on this page work only after it is implemented.

**Previous:** [Autoencoder](1-autoencoder.md) | **Next:** [Fusion](4-fusion.md) | [System overview](0-overview.md) | [Glossary](README.md#glossary)

## Diagram

This is the small CNN with the default settings. The final settings depend on the experiments.

```mermaid
flowchart TD
    photo[/"Photo"/]
    load["load_image<br/>convert to RGB, resize, scale"]
    batch["Add batch dimension"]

    subgraph model["Keras model: models/cnn/cnn.keras"]
        aug["Random flip, rotation, zoom<br/>training only"]
        b1["Block 1: Conv2D 32, 3x3, ReLU<br/>BatchNorm, MaxPool, Dropout 0.15"]
        b2["Block 2: Conv2D 64, 3x3, ReLU<br/>BatchNorm, MaxPool, Dropout 0.15"]
        b3["Block 3: Conv2D 128, 3x3, ReLU<br/>BatchNorm, MaxPool, Dropout 0.15"]
        last["last_conv: Conv2D 128, 3x3, ReLU"]
        gap["GlobalAveragePooling2D<br/>Dropout 0.3"]
        dense["Dense 10, softmax"]
    end

    first["Remove batch dimension"]
    out[/"p_img, to fusion"/]

    photo -- "(H, W, 3) uint8, 0-255<br/>or file path" --> load
    load -- "(128, 128, 3) float32, 0 to 1" --> batch
    batch -- "(1, 128, 128, 3) float32, 0 to 1" --> aug
    aug -- "(1, 128, 128, 3) float32, 0 to 1" --> b1
    b1 -- "(1, 64, 64, 32) float32, any value" --> b2
    b2 -- "(1, 32, 32, 64) float32, any value" --> b3
    b3 -- "(1, 16, 16, 128) float32, any value" --> last
    last -- "(1, 16, 16, 128) float32, 0 or more" --> gap
    gap -- "(1, 128) float32, 0 or more" --> dense
    dense -- "(1, 10) float32, 0 to 1" --> first
    first -- "(10,) float32, 0 to 1, sums to 1" --> out
```

## Reference

### Functions

| Function | Returns |
|---|---|
| `predict_image(img) -> np.ndarray` | Probabilities for one photo, in `config.CLASSES` order |

The first call loads the weights. Later calls in the same process reuse them.

### Inputs and outputs

| Payload | Shape | Type | Values |
|---|---|---|---|
| `img` (array) | `(H, W, 3)`, any height and width | uint8 | 0-255, RGB |
| `img` (path) | - | `str` or path object | An image file that Pillow can open |
| Model input | `(1, 128, 128, 3)` | float32 | 0 to 1 |
| Return value | `(10,)` | float32 | Each 0 or more. The sum is 1, within 0.001 |

- The size 128 is `config.CNN_SIZE`.
- Position `i` in the return value is the probability of `config.CLASSES[i]`.
- `preprocess.load_image` does the resizing and scaling. The caller must not scale the photo.

### Files

| File | Written by | Used for |
|---|---|---|
| `data/processed/{train,val,test}.csv` | `src/make_splits.py` | Training and evaluation. Columns: `path,label,leaf_id` |
| `models/cnn/cnn.keras` | Phakphoom Wongchaiya | The weights that `predict_image` loads. Input `(None, 128, 128, 3)`, output `(None, 10)` softmax |
| `outputs/cnn/sweep.csv` | Phakphoom Wongchaiya | One row for each experiment |
| `outputs/cnn/report.txt` | Phakphoom Wongchaiya | Precision, recall and F1 on the test split |
| `outputs/cnn/confusion_matrix.png` | Phakphoom Wongchaiya | Confusion matrix on the test split |
| `outputs/cnn/gradcam.png` | Phakphoom Wongchaiya | Heatmaps of where the model looked |
| `outputs/gan/healed_test/*.png` | Daniel Merced | Offline scoring of healed images. See [Limits](#limits) |

`outputs/cnn/` also holds the training curves and a text dump of `model.summary()`. Their file names are TBD.

In the CSV files, `path` is relative to `data/` and `label` is an integer from 0 to 9. `leaf_id` identifies the physical leaf in the photo.

### Failure behavior

| Situation | Result |
|---|---|
| The photo is not a leaf | No error. The model still returns probabilities that sum to 1 |
| The array is float with values 0 to 1 | No error, but a wrong result. `load_image` converts the values to uint8, so the photo becomes almost black |
| The array is BGR | No error, but the colors are wrong |
| The path does not exist, or is not an image | Pillow raises an error in `load_image` |
| `models/cnn/cnn.keras` is missing | Loading fails on the first call. There is no fallback |

The CNN never abstains. The [autoencoder](1-autoencoder.md) rejects unusable photos before this step, and [fusion](4-fusion.md) handles low confidence after it.

## How-to

Run every command from the repo root, with the `plant-doctor` environment active.

### Run it alone

1. Put the weights in `models/cnn/cnn.keras`.
2. Replace `leaf.jpg` with your photo, then run:

   ```bash
   python -c "import sys; sys.path.insert(0, 'src'); from config import CLASSES; from cnn_model import predict_image; p = predict_image('leaf.jpg'); print(CLASSES[p.argmax()], p.max())"
   ```

The command prints the top class and its probability.

### Test it

```bash
pytest -q tests/test_contracts.py -k cnn
```

The test sends a random image, 300 pixels high and 220 wide. It checks the output shape, that no value is negative, and that the sum is 1. It does not check the dtype, the class order or the accuracy.

### Replace the weights

1. Train the new model on the `train` split only.
2. Compare it with the current model on the `val` split. Do not use `test` to choose.
3. Make sure that the model takes `(None, 128, 128, 3)` input with values 0 to 1.
4. Make sure that the output is `(None, 10)` softmax, in `config.CLASSES` order.
5. Save the model as `models/cnn/cnn.keras`.
6. Restart any running app or notebook, because the old weights stay in memory.
7. Run the contract test.
8. Run the test-split evaluation again, and replace the files in `outputs/cnn/`.
9. Tell the merge owner to tune [fusion](4-fusion.md) again on validation data.
10. Score the healed images again, and send the new number to Daniel Merced.

## Explanation

### Why this design

- **Probabilities, not one label.** Fusion needs the full vector to weigh the photo against the text, and to see how confident each model is.
- **A small CNN trained from scratch.** It is the base for the graded experiments on kernel size, depth and dropout.
- **MobileNetV2 as a comparison.** This pretrained model shows what transfer learning adds. It also takes values from 0 to 1 and rescales them inside the model, so `predict_image` does not change.
- **Augmentation inside the model.** Keras applies the random flips, rotations and zooms only during training. Prediction code does not need to turn them off.
- **Splits grouped by leaf.** PlantVillage often has several photos of the same leaf. A random split would put near-duplicates in both `train` and `test`, and the test accuracy would look too high.
- **A named last layer.** Grad-CAM reads the `last_conv` layer to show which part of the leaf affected the prediction.

### Limits

- **The final model is TBD.** MobileNetV2 is a comparison, and the team has not decided which model becomes `cnn.keras`. Grad-CAM reads a layer named `last_conv`, which the MobileNetV2 version does not define.
- **Lab photos are easier than field photos.** The team expects high accuracy on PlantVillage and a large drop on PlantDoc field photos. Neither is measured yet.
- **Training and prediction resize differently.** The training design uses `tf.image.resize`, and `load_image` uses Pillow. The two methods can give different pixels when they shrink a photo. The effect on accuracy is not measured.
- **A high probability is not proof.** The model must divide its probability among the 10 classes, even for a problem that it never saw.
- **Healed-image scores are offline evidence only.** The CNN scores 100 [CycleGAN](5-cyclegan.md) healed images and reports the percentage that it calls healthy. This is an evaluation, not a pipeline step. Any weakness in the CNN also affects this number.
