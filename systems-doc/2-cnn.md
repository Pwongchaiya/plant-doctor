# CNN

- **Job:** turn a leaf photo into probabilities for the 10 tomato classes.
- **Owner:** Phakphoom Wongchaiya.
- **Status:** Built. The shipped model is MobileNetV2, trained with the new recipe on lab photos plus PlantDoc garden-train photos. The experiments are in `notebooks/01_cnn.ipynb`.

**Previous:** [Autoencoder](1-autoencoder.md) | **Next:** [Fusion](4-fusion.md) | [System overview](0-overview.md) | [Glossary](README.md#glossary)

## Diagram

This is the shipped MobileNetV2 model. The small CNN from scratch (`build_model`) is the lab baseline only.

```mermaid
flowchart TD
    photo[/"Photo"/]
    crop["center_square<br/>crop the centre square"]
    load["load_image<br/>resize, scale"]
    batch["Add batch dimension"]

    subgraph model["Keras model: models/cnn/cnn.keras"]
        aug["Random flip, rotation, zoom,<br/>brightness, contrast<br/>training only"]
        resize["Resizing to 224x224"]
        scale["mobilenet_v2.preprocess_input<br/>scale to -1 to 1"]
        base["MobileNetV2 base<br/>ImageNet weights, last 30 layers fine-tuned"]
        gap["GlobalAveragePooling2D<br/>Dropout 0.3"]
        dense["Dense 10, softmax"]
    end

    first["Remove batch dimension"]
    out[/"p_img, to fusion"/]

    photo -- "(H, W, 3) uint8, 0-255<br/>or file path" --> crop
    crop -- "PIL image, side = min(H, W)" --> load
    load -- "(128, 128, 3) float32, 0 to 1" --> batch
    batch -- "(1, 128, 128, 3) float32, 0 to 1" --> aug
    aug -- "(1, 128, 128, 3) float32, 0 to 1" --> resize
    resize -- "(1, 224, 224, 3) float32, 0 to 1" --> scale
    scale -- "(1, 224, 224, 3) float32, -1 to 1" --> base
    base -- "(1, 7, 7, 1280) float32, 0 or more" --> gap
    gap -- "(1, 1280) float32, 0 or more" --> dense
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
- `center_square` crops the centre square first, the same as in training. Then `preprocess.load_image` does the resizing and scaling. The caller must not crop or scale the photo.

### Files

| File | Written by | Used for |
|---|---|---|
| `data/processed/{train,val,test}.csv` | `src/make_splits.py` | Training and evaluation. Columns: `path,label,leaf_id` |
| `models/cnn/cnn.keras` | Phakphoom Wongchaiya | The weights that `predict_image` loads. Input `(None, 128, 128, 3)`, output `(None, 10)` softmax |
| `outputs/cnn/sweep.csv` | Phakphoom Wongchaiya | One row for each experiment |
| `outputs/cnn/1_lab_baseline/report.txt` | Phakphoom Wongchaiya | Precision, recall and F1 on the test split |
| `outputs/cnn/1_lab_baseline/confusion_matrix.png` | Phakphoom Wongchaiya | Confusion matrix on the test split |
| `outputs/cnn/gradcam.png` | Phakphoom Wongchaiya | Heatmaps of where the model looked |
| `outputs/gan/healed_test/*.png` | Daniel Merced | Offline scoring of healed images. See [Limits](#limits) |

`outputs/cnn/1_lab_baseline/curves.png` holds the training curves. The transfer-learning, garden-photo and final-test results are in `outputs/cnn/2_transfer/`, `3_garden/` and `4_final/`.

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
9. Tune [fusion](4-fusion.md) again on validation data.
10. Score the healed images again, and send the new number to Daniel Merced.

## Explanation

### Why this design

- **Probabilities, not one label.** Fusion needs the full vector to weigh the photo against the text, and to see how confident each model is.
- **A small CNN trained from scratch as the baseline.** It is the base for the graded experiments on kernel size, depth and dropout. It gets 0.963 on lab photos but only 0.246 on garden photos.
- **MobileNetV2 as the shipped model.** With garden photos in training, it gets 0.482 on garden photos and keeps 0.934 on lab photos. It takes values from 0 to 1 and rescales them inside the model, so the `predict_image` contract does not change.
- **Augmentation inside the model.** Keras applies the random flips, rotations and zooms only during training. Prediction code does not need to turn them off.
- **Splits grouped by leaf.** PlantVillage often has several photos of the same leaf. A random split would put near-duplicates in both `train` and `test`, and the test accuracy would look too high.
- **A named last layer.** Grad-CAM reads the `last_conv` layer to show which part of the leaf affected the prediction.

### Limits

- **Grad-CAM does not work on the shipped model as written.** The notebook Grad-CAM reads a layer named `last_conv`. The MobileNetV2 model does not have that layer.
- **Garden photos are much harder than lab photos.** The shipped model gets 0.934 on the lab test and 0.482 on the PlantDoc garden test. The garden test has only 224 photos, so the 95% range is about 0.42 to 0.55. Mosaic virus recall is 0.188. The garden test is spent, so no more tuning can use it.
- **Training and prediction resize differently.** The training design uses `tf.image.resize`, and `load_image` uses Pillow. The two methods can give different pixels when they shrink a photo. The effect on accuracy is not measured.
- **A high probability is not proof.** The model must divide its probability among the 10 classes, even for a problem that it never saw.
- **Healed-image scores are offline evidence only.** The CNN scores 100 [CycleGAN](5-cyclegan.md) healed images and reports the percentage that it calls healthy. This is an evaluation, not a pipeline step. Any weakness in the CNN also affects this number.
