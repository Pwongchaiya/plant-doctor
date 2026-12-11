# Autoencoder

- **Job:** decide whether a photo is a usable tomato leaf photo, before any diagnosis.
- **Owner:** Mohiveer Kahlon.
- **Status:** Planned. `src/ae_model.py` is a stub, so the commands on this page work only after it is implemented.

**Next:** [CNN](2-cnn.md) | [System overview](0-overview.md) | [Glossary](README.md#glossary)

## Diagram

This is the autoencoder with the default settings. The final settings depend on the experiments.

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
        latent["latent: Flatten, Dense 128"]
        expand["Dense 16384, ReLU<br/>Reshape"]
        d1["Decoder 1: Conv2DTranspose 256, 3x3, stride 2<br/>ReLU, BatchNorm"]
        d2["Decoder 2: Conv2DTranspose 128, 3x3, stride 2<br/>ReLU, BatchNorm"]
        d3["Decoder 3: Conv2DTranspose 64, 3x3, stride 2<br/>ReLU, BatchNorm"]
        d4["Decoder 4: Conv2DTranspose 32, 3x3, stride 2<br/>ReLU, BatchNorm"]
        last["Conv2D 3, 3x3, sigmoid"]
    end

    mse["Mean squared error<br/>model input against model output"]
    gate{"Error at or below<br/>the threshold?"}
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
    latent -- "(1, 128) float32, any value" --> expand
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

The denoising version adds a `GaussianNoise` layer before the first encoder block. It is active only during training.

## Reference

### Functions

| Function | Returns |
|---|---|
| `check_leaf(img) -> tuple[bool, float]` | Whether the photo is usable, and its reconstruction error |
| `reconstruct(img) -> np.ndarray` | The photo as the autoencoder rebuilds it |

The first call to either function loads the weights and the threshold. Later calls in the same process reuse them.

### Inputs and outputs

| Payload | Shape | Type | Values |
|---|---|---|---|
| `img` (array) | `(H, W, 3)`, any height and width | uint8 | 0-255, RGB |
| `img` (path) | - | `str` or path object | An image file that Pillow can open |
| Model input | `(1, 128, 128, 3)` | float32 | 0 to 1 |
| Model output | `(1, 128, 128, 3)` | float32 | 0 to 1 |
| `check_leaf`, first value | - | `bool` | `True` when the error is at or below the threshold |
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
| `data/processed/ae_anomalies/*.png` | Mohiveer Kahlon | Evaluation only. 128x128 RGB images, with the prefix `nonleaf_` or `degraded_` |
| `models/ae/ae.keras` | Mohiveer Kahlon | The full model. Input and output `(None, 128, 128, 3)`, values 0 to 1 |
| `models/ae/encoder.keras` | Mohiveer Kahlon | The encoder half, for the plot of the latent space. Output `(None, latent)` |
| `models/ae/thresholds.json` | Mohiveer Kahlon | The threshold that `check_leaf` loads |
| `outputs/ae/sweep.csv` | Mohiveer Kahlon | One row for each experiment |
| `outputs/ae/error_hist.png` | Mohiveer Kahlon | Histogram of errors for normal leaves and anomalies, with the threshold |

`outputs/ae/` also holds a grid of originals and reconstructions, and a text dump of `model.summary()`. A t-SNE plot of the latent space is optional. Their file names are TBD.

Keys in `thresholds.json`:

| Key | Type | Meaning | Status |
|---|---|---|---|
| `threshold` | `float` | The highest error that `check_leaf` accepts | Required |
| `percentile` | `int`, 99 | The percentile that gave the threshold | TBD. `check_leaf` does not need it |
| `val_mse_mean` | `float` | Mean error on the validation leaves | TBD. `check_leaf` does not need it |

### Failure behavior

| Situation | Result |
|---|---|
| The error is above the threshold | `check_leaf` returns `False` and the error. It does not raise an exception |
| The array is float with values 0 to 1 | No exception, but a wrong result. `load_image` converts the values to uint8, so the photo becomes almost black |
| The array is BGR | No exception, but the colors are wrong, so the error is not reliable |
| The path does not exist, or is not an image | Pillow raises an error in `load_image` |
| `ae.keras` or `thresholds.json` is missing | Loading fails on the first call. There is no fallback |

After a rejection, the pipeline stops and no other model runs. The app shows the error, the reconstruction and this message: "Please upload a clear photo of a single tomato leaf".

`reconstruct` does not accept or reject. It returns an image for rejected photos too.

## How-to

Run every command from the repo root, with the `plant-doctor` environment active.

### Run it alone

1. Put the model in `models/ae/ae.keras`.
2. Put the matching threshold in `models/ae/thresholds.json`.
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

The mock `check_leaf` always accepts the photo, with an error of 0.004. Mocks therefore cannot show what happens after a rejection.

### Set the threshold

Do this again each time `ae.keras` or the image loading changes.

1. Load the photos in the `val` split at 128x128, with values 0 to 1. Use normal leaves only, from all 10 classes.
2. Write down which resize method you used. See [Limits](#limits) for the reason.
3. Calculate the reconstruction error of each photo separately. Call the list `val_err`.
4. Take the 99th percentile:

   ```python
   threshold = float(np.percentile(val_err, 99))
   ```

5. Save the value under the key `threshold` in `models/ae/thresholds.json`.
6. Restart any running app or notebook, because the old threshold stays in memory.
7. Run the contract test.
8. On the `test` split, measure the percentage of leaves that the threshold rejects.
9. On the anomaly set, measure the percentage of images that the threshold rejects.
10. Calculate the ROC AUC from both sets of errors, and replace `outputs/ae/error_hist.png`.

Do not change the threshold to improve the numbers from steps 8 to 10.

## Explanation

### Why this design

- **A check before the diagnosis.** The CNN always picks from its 10 classes, even for a photo of a cat. This check can stop such a photo before the CNN makes a confident wrong guess.
- **Reconstruction error as the signal.** The autoencoder learns to rebuild tomato leaf photos only. It should rebuild other photos badly, so their error should be higher.
- **Training on all 10 classes.** The check must accept diseased leaves too. An autoencoder trained only on healthy leaves could reject the photos that most need a diagnosis.
- **A small latent vector.** The model must compress 49,152 input values into 128. This makes it learn what leaves look like, and makes simple copying harder.
- **A threshold from normal leaves only.** No examples of bad photos are needed to set it. The anomaly set then stays separate, for evaluation.
- **The 99th percentile.** By design, about 1% of the validation leaves are above the threshold. A lower percentile would catch more bad photos, but would also reject more good ones.
- **Clean targets for denoising.** The noise layer is inside the model, so the target stays the original photo. The error then measures how well the model removes the noise.

### Limits

- **The final settings are TBD.** The experiments compare latent sizes of 32, 64, 128 and 256, three and four encoder blocks, BatchNorm on and off, and denoising against plain.
- **Some good photos are rejected.** The 1% applies to the validation leaves. The rate for new photos is not measured yet, and it may be higher for field photos. PlantVillage photos come from a lab.
- **The threshold and the live check may resize differently.** The shared training loader uses `tf.image.resize`, and `check_leaf` uses Pillow through `load_image`. The two methods can give different pixels when they shrink a photo.
- **A resize difference can change the decision directly.** `check_leaf` compares the error itself to a fixed threshold. If the threshold comes from photos resized the other way, the check may accept or reject too many. The effect is not measured.
- **Some bad photos may pass.** Dark or blurry photos contain little detail, so they can be easy to rebuild. Their error may stay below the threshold.
- **Passing is not proof of a tomato leaf.** A leaf from another plant may also have a low error. The anomaly set has no planned group for this case, so the evaluation may not measure it.
- **The anomaly set is small and partly artificial.** It has about 300 non-leaf images and about 200 degraded leaves. The non-leaf images may be 32x32 pictures made larger, which do not look like phone photos.
