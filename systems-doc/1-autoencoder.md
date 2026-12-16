# Autoencoder

- **Job:** decide whether a photo is a usable tomato leaf photo, before any diagnosis.
- **Owner:** Mohiveer Kahlon.
- **Status:** Built and trained. The check uses a low and a high limit. The experiments are in `notebooks/04_ae.ipynb`, and the low limit comes from `notebooks/05_full_system.ipynb`.

**Next:** [CNN](2-cnn.md) | [System overview](0-overview.md) | [Glossary](README.md#glossary)

## Diagram

This is the final autoencoder. Its latent vector has 256 values. The default in `build_autoencoder` is 128.

```mermaid
flowchart TD
    photo[/"Photo"/]
    load["load_image<br/>convert to RGB, resize, scale"]
    batch["Add batch dimension"]

    subgraph model["Keras model: models/ae/ae.keras"]
        e1["Encoder 1: Conv2D 32, 3x3, stride 2<br/>ReLU, BatchNorm"]
        e2["Encoder 2: Conv2D 64, 3x3, stride 2<br/>ReLU, BatchNorm"]
        e3["Encoder 3: Conv2D 128, 3x3, stride 2<br/>ReLU, BatchNorm"]
        e4["Encoder 4: Conv2D 256, 3x3, stride 2<br/>ReLU, BatchNorm"]
        latent["latent: Flatten, Dense 256"]
        expand["Dense 16384, ReLU<br/>Reshape"]
        d1["Decoder 1: Conv2DTranspose 256, 3x3, stride 2<br/>ReLU, BatchNorm"]
        d2["Decoder 2: Conv2DTranspose 128, 3x3, stride 2<br/>ReLU, BatchNorm"]
        d3["Decoder 3: Conv2DTranspose 64, 3x3, stride 2<br/>ReLU, BatchNorm"]
        d4["Decoder 4: Conv2DTranspose 32, 3x3, stride 2<br/>ReLU, BatchNorm"]
        last["Conv2D 3, 3x3, sigmoid"]
    end

    mse["Mean squared error<br/>model input against model output"]
    gate{"Error from 0.00078<br/>to 0.00904?"}
    yes[/"check_leaf: True and the error<br/>continue to the CNN"/]
    no[/"check_leaf: False and the error<br/>the pipeline stops"/]
    image["Remove batch dimension<br/>scale to 0-255"]
    recon[/"reconstruct: image for the app"/]

    photo -- "(H, W, 3) uint8, 0-255<br/>or file path" --> load
    load -- "(128, 128, 3) float32, 0 to 1" --> batch
    batch -- "(1, 128, 128, 3) float32, 0 to 1" --> e1
    e1 -- "(1, 64, 64, 32) float32, any value" --> e2
    e2 -- "(1, 32, 32, 64) float32, any value" --> e3
    e3 -- "(1, 16, 16, 128) float32, any value" --> e4
    e4 -- "(1, 8, 8, 256) float32, any value" --> latent
    latent -- "(1, 256) float32, any value" --> expand
    expand -- "(1, 8, 8, 256) float32, 0 or more" --> d1
    d1 -- "(1, 16, 16, 256) float32, any value" --> d2
    d2 -- "(1, 32, 32, 128) float32, any value" --> d3
    d3 -- "(1, 64, 64, 64) float32, any value" --> d4
    d4 -- "(1, 128, 128, 32) float32, any value" --> last
    last -- "(1, 128, 128, 3) float32, 0 to 1" --> mse
    batch -- "(1, 128, 128, 3) float32, 0 to 1" --> mse
    mse -- "float, 0 or more" --> gate
    gate -- "Yes" --> yes
    gate -- "No" --> no
    last -- "(1, 128, 128, 3) float32, 0 to 1" --> image
    image -- "(128, 128, 3) uint8, 0-255" --> recon
```

A denoising version, with a `GaussianNoise` layer before the first encoder block, was tested but not used. See [Final settings](#final-settings).

## Reference

### Functions

| Function | Returns |
|---|---|
| `check_leaf(image) -> tuple[bool, float]` | Whether the photo is usable, and its reconstruction error |
| `reconstruct(image) -> np.ndarray` | The photo as the autoencoder rebuilds it |

The first call to either function loads the weights. The first call to `check_leaf` also loads the limits. Later calls in the same process reuse them.

The module also has helpers for training: `build_autoencoder`, `split_encoder`, `photo_errors`, `load_thresholds` and `load_autoencoder`.

### Inputs and outputs

| Payload | Shape | Type | Values |
|---|---|---|---|
| `image` (array) | `(H, W, 3)`, any height and width | uint8 | 0-255, RGB |
| `image` (path) | - | `str` or path object | An image file that Pillow can open |
| Model input | `(1, 128, 128, 3)` | float32 | 0 to 1 |
| Model output | `(1, 128, 128, 3)` | float32 | 0 to 1 |
| `check_leaf`, first value | - | `bool` | `True` when the error is from the low limit to the high limit. A value equal to a limit passes |
| `check_leaf`, second value | - | `float` | 0 or more. Lower means a closer match |
| `reconstruct` return value | `(128, 128, 3)` | uint8 | 0-255, RGB |

- The size 128 is `config.CNN_SIZE`. The CNN uses the same size.
- The reconstruction error is the mean squared error over all pixels and color channels, on the 0 to 1 scale.
- `preprocess.load_image` does the resizing and scaling. The caller must not scale the photo.
- In the [final result](0-overview.md#final-result-pipelineresult), these values are `usable_leaf`, `recon_error` and `reconstruction`.

### Files

| File | Written by | Used for |
|---|---|---|
| `data/processed/{train,val,test}.csv` | `src/make_splits.py` | Training, the threshold and evaluation. See [CNN files](2-cnn.md#files) for the format |
| `data/processed/ae_anomalies/*.png` | `src/make_ae_anomalies.py` | Evaluation only. 128x128 RGB images, named `nonleaf_NNN.png` or `degraded_<kind>_NNN.png`. Not in the repo: run `python src/make_ae_anomalies.py` to make them |
| `models/ae/ae.keras` | Mohiveer Kahlon | The full model. Input and output `(None, 128, 128, 3)`, values 0 to 1 |
| `models/ae/encoder.keras` | Mohiveer Kahlon | The encoder half, for the plot of the latent space. Output `(None, 256)` |
| `models/ae/thresholds.json` | Mohiveer Kahlon, and Phakphoom Wongchaiya for the low limit | The two limits that `check_leaf` loads |
| `outputs/ae/sweep.csv` | Mohiveer Kahlon | One row for each experiment |
| `outputs/ae/error_hist.png` | Mohiveer Kahlon | Histogram of errors for normal leaves and anomalies. It shows the high limit of the Experiment 3 model only |
| `outputs/ae/anomaly_groups.csv` | Mohiveer Kahlon | Mean error and rejection rate for each kind of bad photo |

`outputs/ae/` also holds `reconstructions.png`, `model_summary.txt`, `latent_tsne.png`, `latent_sweep.png`, `curves.png`, `denoising.csv`, `denoising.png` and `anomaly_examples.png`.

Keys in `thresholds.json`:

| Key | Value | Meaning | Used by `check_leaf` |
|---|---|---|---|
| `threshold` | 0.0090422 | The high limit: the highest error that `check_leaf` accepts | Yes, required |
| `threshold_low` | 0.00078356 | The low limit: the lowest error that `check_leaf` accepts | Yes. If it is missing, there is no low limit |
| `percentile` | 99 | The percentile that gave the high limit | No, a record only |
| `percentile_low` | 1 | The percentile that gave the low limit | No, a record only |
| `val_mse_mean` | 0.00318691 | Mean error on the validation leaves | No, a record only |

### Final settings

| Setting | Value |
|---|---|
| Model | Latent size 256, 4 encoder blocks, BatchNorm, no noise layer. 9,775,747 parameters |
| Training photos | All 10 classes: 12,681 `train`, 2,731 `val` and 2,748 `test` |
| Training | Mean squared error, Adam 1e-3, batch 64, seed 42. At most 60 epochs, with early stopping on validation loss (patience 8, best weights restored). It stopped after 29 epochs, and the best was epoch 21 |

The latent size, the number of blocks and BatchNorm were each chosen by the lowest validation error, not by the anomaly set. Noise levels of 0.05, 0.1 and 0.2 gave no lower validation error, so the final model has no noise layer. `outputs/ae/sweep.csv` has every run.

### Results

| Measure | Value |
|---|---|
| Mean error on `val` / `test` | 0.003187 / 0.003058 |
| `test` leaves above the high limit | 0.47% |
| Anomaly images above the high limit | 50.9% |
| ROC AUC, normal leaves against anomalies | 0.730 |

These results use the high limit only. There is no saved result for the two limits together on the `test` split or the anomaly set.

The next table shows which bad photos the high limit rejects. It comes from the Experiment 3 model, which is close to the final one but not the same (`outputs/ae/anomaly_groups.csv`):

| Kind of photo | Photos | Rejected |
|---|---|---|
| Not a leaf | 300 | 77.7% |
| Too bright | 29 | 62.1% |
| Blurred, shaken, dark, crushed, covered or too close | 29 of each | 0% |

Blurred photos passed because they are easy to rebuild. The low limit was added for that reason.

### Failure behavior

| Situation | Result |
|---|---|
| The error is above the high limit, or below the low limit | `check_leaf` returns `False` and the error. It does not raise an exception |
| The array is float with values 0 to 1 | No exception, but a wrong result. `load_image` converts the values to uint8, so the photo becomes almost black |
| The array is BGR | No exception, but the colors are wrong, so the error is not reliable |
| The path does not exist, or is not an image | Pillow raises an error in `load_image` |
| `ae.keras` is missing | Loading fails on the first call. There is no fallback |
| `thresholds.json` is missing | `check_leaf` fails on the first call. `reconstruct` still works |
| `thresholds.json` has no `threshold_low` | No error, but only the high limit applies, so blurred photos can pass |

After a rejection, the pipeline stops and no other model runs. The app shows the error, the reconstruction and this message: "Please try another photo. Use a clear photo of one whole tomato leaf on a plain background." The pipeline does not save the result.

`reconstruct` does not accept or reject. It returns an image for rejected photos too.

## How-to

Run every command from the repo root, with the `plant-doctor` environment active.

### Run it alone

1. Put the model in `models/ae/ae.keras`.
2. Put the matching limits in `models/ae/thresholds.json`.
3. Replace `leaf.jpg` with your photo, then run:

   ```bash
   python -c "import sys; sys.path.insert(0, 'src'); from ae_model import check_leaf; print(check_leaf('leaf.jpg'))"
   ```

4. To see the reconstruction, run:

   ```bash
   python -c "import sys; sys.path.insert(0, 'src'); from PIL import Image; from ae_model import reconstruct; Image.fromarray(reconstruct('leaf.jpg')).save('outputs/ae/reconstruction.png')"
   ```

The first command prints the decision and the error. The second saves the image in `outputs/ae/`.

### Test it

```bash
pytest -q tests/test_contracts.py -k ae
```

The test sends a random image, 300 pixels high and 220 wide. It checks that `check_leaf` returns a boolean and a float of 0 or more. It also checks the shape and dtype from `reconstruct`.

It does not check whether the decision is correct. To check the decision, run one leaf photo and one non-leaf photo through `check_leaf`.

Two more checks need no photos or weights:

```bash
python src/ae_model.py
pytest -q tests/test_ae_anomalies.py
```

The first builds the model and checks its shapes. The second checks the code that makes the anomaly set.

The mock `check_leaf` always accepts the photo, with an error of 0.004. Mocks therefore cannot show what happens after a rejection.

### Set the threshold

Do this again each time `ae.keras` or the image loading changes.

1. Load the photos in the `val` split at 128x128, with values 0 to 1. Use normal leaves only, from all 10 classes.
2. Use `preprocess.load_image` to load them, because `check_leaf` does too.
3. Calculate the reconstruction error of each photo separately. Call the list `val_err`.
4. Take the 99th and the 1st percentile:

   ```python
   threshold = float(np.percentile(val_err, 99))
   threshold_low = float(np.percentile(val_err, 1))
   ```

5. Save the values under the keys `threshold` and `threshold_low` in `models/ae/thresholds.json`.
6. Restart any running app or notebook, because the old limits stay in memory.
7. Run the contract test.
8. On the `test` split, measure the percentage of leaves that each limit rejects.
9. On the anomaly set, measure the percentage of images that each limit rejects.
10. Calculate the ROC AUC from both sets of errors, and replace `outputs/ae/error_hist.png`.

Do not change the limits to improve the numbers from steps 8 to 10.

## Explanation

### Why this design

- **A check before the diagnosis.** The CNN always picks from its 10 classes, even for a photo of a cat. This check can stop such a photo before the CNN makes a confident wrong guess.
- **Reconstruction error as the signal.** The autoencoder learns to rebuild tomato leaf photos only. It should rebuild other photos badly, so their error should be higher.
- **Training on all 10 classes.** The check must accept diseased leaves too. An autoencoder trained only on healthy leaves could reject the photos that most need a diagnosis.
- **A small latent vector.** The model must compress 49,152 input values into 256. This makes it learn what leaves look like, and makes simple copying harder.
- **Limits from normal leaves only.** No examples of bad photos are needed to set the values. But the low limit exists because blurred photos passed the first check, so bad-photo results for the two limits are not fully independent.
- **The 99th and 1st percentiles.** By design, about 1% of the validation leaves are above the high limit, and about 1% are below the low limit. Tighter limits would catch more bad photos, but would also reject more good ones.
- **A low limit.** A very blurred photo has little detail, so the model rebuilds it too well. An error that is too low is therefore a warning sign too.

### Limits

- **Some good photos are rejected.** The model learned only lab photos: one whole leaf on a plain background. In one test, a sharp close-up on a blue background got an error of 0.032 and was rejected. The rate for garden photos is not measured.
- **Some bad photos pass.** The low limit helps with strong blur only. Most dark photos still pass, and the results above show no rejections for covered, crushed or too-close photos.
- **Passing is not proof of a tomato leaf.** A leaf from another plant may also have a low error. The anomaly set has no planned group for this case, so the evaluation may not measure it.
- **The anomaly set is small and partly artificial.** It has 300 non-leaf images from Imagenette and 203 damaged `test` leaves: 7 kinds of damage, with 29 photos of each.
