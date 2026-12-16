# CycleGAN

- **Job:** turn a leaf photo into an illustration of the same leaf, either healed or diseased.
- **Owner:** Daniel Merced.
- **Status:** Built, and trained for Early blight only. The experiments are in `notebooks/03_gan.ipynb`.

**Previous:** [Fusion](4-fusion.md) | [System overview](0-overview.md) | [Glossary](README.md#glossary) | **Offline scoring:** [CNN](2-cnn.md)

## Diagram

Each disease has two generators, `G` and `F`. They have the same layers but different weights. The diagram shows one call to `heal` or `show_disease`. Reflection padding comes before each 7x7 convolution and each convolution in a residual block.

```mermaid
flowchart TD
    photo[/"Photo, or an image from heal"/]
    name[/"disease<br/>full class name"/]
    load["load_image<br/>convert to RGB, resize, scale"]
    range["to_gan_range<br/>Add batch dimension"]
    pick["Choose the generator<br/>heal: G.keras<br/>show_disease: F.keras"]

    subgraph model["Generator: models/gan/&lt;disease_slug&gt;/G.keras or F.keras"]
        c1["Conv2D 64, 7x7<br/>InstanceNorm, ReLU"]
        d1["Downsample: Conv2D 128, 3x3, stride 2<br/>InstanceNorm, ReLU"]
        d2["Downsample: Conv2D 256, 3x3, stride 2<br/>InstanceNorm, ReLU"]
        res["6 residual blocks: 2 x Conv2D 256, 3x3<br/>InstanceNorm, skip connection"]
        u1["Upsample: Conv2DTranspose 128, 3x3, stride 2<br/>InstanceNorm, ReLU"]
        u2["Upsample: Conv2DTranspose 64, 3x3, stride 2<br/>InstanceNorm, ReLU"]
        last["Conv2D 3, 7x7, tanh"]
    end

    back["Remove batch dimension<br/>from_gan_range"]
    u8["Multiply by 255<br/>convert to uint8"]
    median["heal only: 3x3 median filter"]
    out[/"Healed or warning image, to the app"/]

    photo -- "(H, W, 3) uint8, 0-255<br/>or file path" --> load
    load -- "(128, 128, 3) float32, 0 to 1" --> range
    range -- "(1, 128, 128, 3) float32, -1 to 1" --> c1
    name -- "str" --> pick
    pick -. "loads the weights" .-> model
    c1 -- "(1, 128, 128, 64) float32, 0 or more" --> d1
    d1 -- "(1, 64, 64, 128) float32, 0 or more" --> d2
    d2 -- "(1, 32, 32, 256) float32, 0 or more" --> res
    res -- "(1, 32, 32, 256) float32, any value" --> u1
    u1 -- "(1, 64, 64, 128) float32, 0 or more" --> u2
    u2 -- "(1, 128, 128, 64) float32, 0 or more" --> last
    last -- "(1, 128, 128, 3) float32, -1 to 1" --> back
    back -- "(128, 128, 3) float32, 0 to 1" --> u8
    u8 -- "heal: (128, 128, 3) uint8, 0-255" --> median
    median -- "(128, 128, 3) uint8, 0-255" --> out
    u8 -- "show_disease: (128, 128, 3) uint8, 0-255" --> out
```

The pipeline gives each function a different image:

| Result from fusion | `heal` receives | `show_disease` receives |
|---|---|---|
| Disease in `available_diseases()` | The original photo | The healed image from `heal` |
| Healthy | Not called | The original photo |
| Disease not in `available_diseases()` | Not called | Not called |
| Uncertain, and the label is a disease | Not called | Not called |
| Uncertain, and the label is healthy | Not called | Not called |

## Reference

### Functions

| Function | Generator | Returns |
|---|---|---|
| `heal(image, disease, smoothed=True) -> np.ndarray` | `G`, diseased to healthy | The leaf without the disease |
| `show_disease(image, disease) -> np.ndarray` | `F`, healthy to diseased | The leaf with signs of the disease |
| `available_diseases() -> list[str]` | None | The diseases that the pipeline can illustrate, in `config.GAN_DISEASES` order |

- `disease` defaults to `"Tomato___Early_blight"`.
- `smoothed=True` applies a 3x3 median filter, because `G` adds a fine grain. `smoothed=False` returns the raw generator output.
- The first call for a disease loads the generator that it needs. Later calls in the same process reuse it.
- `available_diseases` returns the names in `config.GAN_DISEASES` that have a `G.keras` file. It does not check for `F.keras`.

### Inputs and outputs

| Payload | Shape | Type | Values |
|---|---|---|---|
| `image` (array) | `(H, W, 3)`, any height and width | uint8 | 0-255, RGB |
| `image` (path) | - | `str` or path object | An image file that Pillow can open |
| `disease` | - | `str` | A full class name that is in `available_diseases()` |
| Generator input | `(1, 128, 128, 3)` | float32 | -1 to 1 |
| Generator output | `(1, 128, 128, 3)` | float32 | -1 to 1 |
| Return value of `heal` and `show_disease` | `(128, 128, 3)` | uint8 | 0-255, RGB |
| Return value of `available_diseases` | - | `list[str]` | Full class names. The list can be empty |

- The size 128 is `config.GAN_SIZE`.
- The range -1 to 1 exists only inside this module. The caller sends and receives uint8 images.
- The output of `heal` is a valid input for `show_disease` and for `predict_image`.

### Files

| File | Written by | Used for |
|---|---|---|
| `data/processed/{train,val,test}.csv` | `src/make_splits.py` | Training and evaluation. [CNN](2-cnn.md#files) describes the columns |
| `models/gan/<disease_slug>/G.keras` | Daniel Merced | The weights for `heal`. Input and output `(None, 128, 128, 3)`, -1 to 1 |
| `models/gan/<disease_slug>/F.keras` | Daniel Merced | The weights for `show_disease`. Same shapes and range |
| `outputs/gan/loss.csv` | Daniel Merced | One row for each epoch: losses, discriminator accuracy, learning rate and time. The losses and accuracies look like values from the last step of each epoch, not averages |
| `outputs/gan/grid_epoch_NNN.png` | Daniel Merced | Sample images, saved at epoch 1 and every 5 epochs |
| `outputs/gan/sweep.csv` | Daniel Merced | One row for each of the 5 experiments. The sample images are in `outputs/gan/sweep/` |
| `outputs/gan/healed_test/*.png` | Daniel Merced | Output of `heal` on the Early blight `test` photos, for offline scoring by the CNN. 152 images, 128 x 128, uint8 |
| `outputs/gan/healed_test_scores.csv` | Daniel Merced | What the CNN says about the test photos before and after `heal` |

`outputs/gan/` also holds `loss_curves.png`, `model_summary.txt` and `test_example.png`.

`<disease_slug>` is the part of the class name after `___`, in lower case. Nothing else changes, so a space stays a space:

| Class name | Folder |
|---|---|
| `Tomato___Early_blight` | `early_blight` |
| `Tomato___Tomato_mosaic_virus` | `tomato_mosaic_virus` |
| `Tomato___Spider_mites Two-spotted_spider_mite` | `spider_mites two-spotted_spider_mite` |

### Training setup

| Setting | Value |
|---|---|
| Photos, Early blight / healthy | `train` 679 / 1,077, `val` 169 / 281, `test` 152 / 233 |
| Generators | 64 filters, 6 residual blocks, 7,841,411 parameters each |
| Discriminators | Two, one for healthy and one for diseased photos. Each scores a 16 x 16 grid of patches. 2,765,633 parameters each. They are not saved |
| Adversarial loss | Least squares. The discriminator loss is halved |
| Cycle loss | Mean absolute error, weight 10 |
| Identity loss | Mean absolute error, weight 5. It tells a generator not to change a photo that is already in its target set |
| Training | 40 epochs of 679 steps, batch 1, Adam 2e-4 with beta_1 0.5. The learning rate falls from epoch 21. 58.6 minutes |
| Augmentation | Resize to 142 x 142, random 128 x 128 crop, random left-right flip |

An epoch ends when the smaller set of photos runs out.

### Results

The [CNN](2-cnn.md) scored the 152 Early blight `test` photos (`outputs/gan/healed_test_scores.csv`):

| Images | CNN says healthy | CNN says Early blight |
|---|---|---|
| Original photos | 0% | 84.9% |
| Raw output of `G` | 98.7% | 0% |
| Output of `heal`, which the app shows | 78.9% | 0% |

On `val`, the final model has a cycle error of 0.036.

The sweep trained 5 settings for 10 epochs each. The table gives the share of healed `val` images that the CNN calls healthy:

| Run | CNN says healthy |
|---|---|
| Baseline | 90.5% |
| No identity loss | 69.2% |
| Cycle weight 5 | 96.4% |
| 32 filters | 71.0% |
| Learning rate 1e-4 | 88.2% |

The final model uses the baseline settings. The notebook does not record why it does not use cycle weight 5, which scored higher.

### Failure behavior

| Situation | Result |
|---|---|
| The disease is not in `config.GAN_DISEASES`, or has no `G.keras` | `available_diseases` leaves it out. The pipeline skips the images and still returns the diagnosis and tips |
| No disease has a `G.keras` | `available_diseases` returns an empty list. The pipeline makes no images, not even for a healthy leaf |
| `G.keras` exists but `F.keras` is missing | `available_diseases` still lists the disease. `heal` works, then `show_disease` raises an error. `pipeline.run` fails and returns no result, so the diagnosis is lost too |
| The first listed disease has no `F.keras` | The same error also occurs for every healthy leaf |
| A direct call names a disease that has no weights | Loading fails. There is no fallback |
| `disease` is a display name, such as `"Early blight"` | `IndexError`, because the name has no `___` |
| The photo does not show the named disease | No error. The generator still returns an image, which has no useful meaning |
| The array is float with values 0 to 1 | No error, but a wrong result. `load_image` turns the photo almost black |
| The path does not exist, or is not an image | Pillow raises an error in `load_image` |

## How-to

Run every command from the repo root, with the `plant-doctor` environment active.

### Run it alone

1. The weights are in the repo, in `models/gan/early_blight/`.
2. Replace `leaf.jpg` with a photo of a leaf with Early blight, then run:

   ```bash
   python -c "import sys; sys.path.insert(0, 'src'); from PIL import Image; from gan_model import heal, show_disease; d = 'Tomato___Early_blight'; h = heal('leaf.jpg', d); Image.fromarray(h).save('healed.png'); Image.fromarray(show_disease(h, d)).save('warning.png')"
   ```

The command saves `healed.png` and `warning.png` in the repo root. Do not commit them.

### Test it

```bash
pytest -q tests/test_contracts.py -k gan
```

The test needs the weights for at least one disease. It sends a random image to `heal`, then sends the result to `show_disease`. It checks the shape and dtype of both images, and that each available disease is in `config.CLASSES`.

It runs the generators for the first available disease only. It does not check that the images look correct.

### Add a disease

A new disease needs trained weights and an entry in `config.py`. With only one of them, the pipeline does not use the disease.

1. Choose a disease from `config.CLASSES`.
2. Train a new pair of generators on the `train` split only. Use photos of the disease as one set and photos of healthy leaves as the other.
3. Examine the sample grids from the `val` split. Continue only if the healed leaves look correct.
4. Find the folder name with the slug rule in [Files](#files).
5. Save both generators in that folder, as `G.keras` and `F.keras`. Make sure that `G` is the diseased-to-healthy direction.
6. Add the full class name to the end of `GAN_DISEASES` in `src/config.py`. The first available disease is the one that healthy leaves show.
7. Restart any running app or notebook.
8. Run the contract test.
9. Run the command in [Run it alone](#run-it-alone) with the new class name and a photo of that disease. The contract test does not cover the second disease in the list.
10. Run `heal` on the `test` photos of the new disease, and ask Phakphoom Wongchaiya to score the results. The output folder for a second disease is TBD.

## Explanation

### Why this design

- **Unpaired training.** No one has photos of the same leaf both diseased and healthy. A CycleGAN learns from two separate sets of photos instead.
- **Two directions.** Training needs both `G` and `F`, because an image that goes through both must come back close to the original. This cycle loss pushes the generators to keep the same leaf. The system uses `G` for the healed image and `F` for the warning image.
- **The warning starts from the healed image.** `F` learned from healthy leaves, so a diseased photo is not the input that it expects. A healthy leaf needs no healing, so the pipeline sends the original photo.
- **One pair for each disease.** Each pair learns one kind of damage. Only Early blight is trained. Other diseases are future work.
- **The -1 to 1 range stays inside.** The last layer is tanh, which gives values from -1 to 1. Conversion inside the module keeps that range away from the other components.
- **A check before each call.** `available_diseases` lets the pipeline skip the images for a disease with no weights, instead of failing.

### Limits

- **The images are AI-generated illustrations.** A healed image is not evidence that the plant can recover or that a treatment works. A warning image is not a forecast. The app must label both as AI-generated.
- **Early blight is the only disease in `config.GAN_DISEASES` today.** The other eight diseases get a diagnosis and tips, but no images.
- **A healthy leaf shows one disease only.** The pipeline uses the first available disease. This does not mean that the leaf is at risk of that disease.
- **A missing `F.keras` is found too late.** `available_diseases` checks only for `G.keras`. See [Failure behavior](#failure-behavior).
- **The generators can change more than the disease.** Training can cause color shifts, or similar output for every photo (mode collapse). In the full-system notebook, one healed image of two keeps a dark tip and has green smudges on the background.
- **The warning image can be weak.** In the same notebook, it shows little or no disease for two of three leaves.
- **The training photos come from a lab.** PlantVillage photos have plain backgrounds, so results on field photos may be worse.
- **Output is small and square.** The module resizes every photo to 128 x 128, so a photo that is not square looks stretched or squashed.
- **Training and prediction resize differently.** Training uses `tf.image.resize`, and the module uses Pillow through `load_image`. The two methods can give different pixels when they shrink a photo. The effect is not measured.
- **The CNN score is indirect evidence.** A high score shows that the CNN accepts the images, not that they are realistic. Nothing measures realism directly.
