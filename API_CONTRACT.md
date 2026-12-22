# API contract: the twelve functions every student's `flysort` package provides

The notebooks in `notebooks/` are the same for every student. They work because every student's package answers to the same twelve function names, takes the same inputs and returns results in the same shape. **What happens inside each function is up to you.** Two students can have completely different networks, augmentations and training loops, and the same notebook cell will run for both.

Rules:

1. All twelve functions are importable from the top of the package: `import flysort`, then `flysort.train_model(...)`.
2. Names, parameter names and the shape of what is returned are fixed. Do not rename anything. You may add extra optional parameters with defaults, and extra columns or dictionary keys beyond the required ones.
3. The notebooks never touch PyTorch directly. They pass plain things in (tables, dictionaries, file paths) and get plain things back.
4. If a notebook cell fails, fix the package, not the notebook.
5. Check your package against this contract at any time:

```bash
uv run python tools/check_api.py            # are the twelve functions there, with the right parameters?
uv run python tools/check_api.py --smoke    # do they run and return the right shapes? (about a minute, uses 32 images)
```

## Shared conventions

- **Tables** are pandas DataFrames. **Sex** is the string `"M"` or `"F"`. **p_male** is a number from 0 to 1: the model's probability that the fly is male.
- **The manifest** is the table stored in `splits/split_manifest.csv`, with columns `filename, fly_id, sex, split`, where `split` is `"train"`, `"val"` or `"test"`.
- **A predictions table** has columns `filename, fly_id, sex, p_male`: one row per image, with the true sex alongside the model's probability.
- **A forced call** is male when `p_male >= 0.5`, otherwise female.
- **Paths** are relative to the project folder. Images are in `<data_dir>/images/`. Each is a full camera frame with one fly somewhere in it. What part of the frame the network gets to see is your decision, and it is made inside your functions.
- **A saved model file** contains everything `predict_images` needs to rebuild the network and prepare an image the same way training did. Nothing else has to be remembered.

---

## Data

### 1. `make_split(labels, seed=555, val_fraction=0.15, test_fraction=0.15)`

Assign every image to training, validation or test.

- **Takes** `labels`: the table from `data/labels.csv` (`filename, sex, fly_id, ...`).
- **Returns** the manifest: one row per row of `labels`, columns `filename, fly_id, sex, split`.
- **Must** put all images of one `fly_id` in the same split; divide each sex in about the stated fractions; give the same answer every time for the same `seed`.

### 2. `simple_baseline(manifest, data_dir="data")`

A simple model that is **not** a neural network, as a number for the CNN to beat.

- **Returns** a dictionary with `name` (a short description, such as `"logistic regression on fly size and darkness"`), `val_accuracy` (0 to 1) and `n_val_images`.
- **Must** fit on the training split only and score on the validation split only.

## Model and training

### 3. `default_config()`

Your settings, in one place.

- **Returns** a dictionary containing at least `image_size` (pixels per side fed to the network), `epochs`, `batch_size` and `learning_rate`. Add whatever else your code needs (augmentation switches, network width, and so on).

### 4. `describe_model(config)`

What is the network made of?

- **Returns** a table with columns `layer, output_shape, n_parameters`: one row per layer, in order, for one input image of `config["image_size"]`.

### 5. `train_model(manifest, config, seed=0, shuffle_labels=False, max_train_images=None, train_fraction=1.0, save_as=None, data_dir="data")`

Train one network. With your default settings it starts from random weights. (An investigation may add a setting of its own that starts from pretrained weights.)

- **Returns** a dictionary with
  - `history`: a table with columns `epoch` (starting at 1), `train_loss`, `val_loss`, `train_accuracy`, `val_accuracy`, one row per epoch;
  - `best_epoch`: the epoch whose weights were kept;
  - `model_path`: where the kept weights were saved (`save_as`), or `None`;
  - `seconds`: how long training took.
- **Must** fit on `split == "train"`, score each epoch on `split == "val"`, and never read `split == "test"`.
- **Must** keep, and save to `save_as` if given, the weights from `best_epoch`, chosen by a rule you can state.
- **Options the notebooks rely on:**
  - `seed`: the same seed and inputs give the same result, as far as the hardware allows.
  - `shuffle_labels=True`: randomly reassign the training labels among the training images before training. Validation labels stay as they are. This is the leakage control.
  - `max_train_images=N`: train on only `N` training images, half of each sex, with augmentation switched off. This is the memorization control.
  - `train_fraction=f`: train on only that fraction of the training *flies*.

### 6. `predict_images(model_path, filenames, image_dir)`

The one road from images to probabilities. The notebooks, `predict.py` and your virtual sorter all go through it.

- **Takes** a saved model file, a list of image file names, and the folder they are in.
- **Returns** a table with columns `filename, p_male`: one row per file name, in the order given.
- **Must** work on a folder it has never seen, without labels and without the internet, on a laptop with no GPU.

### 7. `final_test_predictions(model_path, manifest, i_have_frozen_the_model=False, data_dir="data")`

The only function allowed to read the test split.

- **Returns** a predictions table (`filename, fly_id, sex, p_male`) for every image with `split == "test"`.
- **Must** raise an error, without reading anything, unless `i_have_frozen_the_model=True`.

## Evaluation

All five take a predictions table (`filename, fly_id, sex, p_male`).

### 8. `evaluate(predictions, threshold=0.5)`

- **Returns** a dictionary with `n_images`, `n_flies`, `accuracy`, `male_recall` (share of truly male images called male), `female_recall`, `auc` (area under the ROC curve, male as the positive class) and `confusion`.
- `confusion` is a dictionary of four counts, `MM`, `MF`, `FM`, `FF`. The first letter is the true sex, the second is the call. `MF` is the number of male images called female.
- A fly is called male when `p_male >= threshold`.

### 9. `confidence_interval(predictions, metric="accuracy", level=0.95, n_boot=2000, seed=0)`

- **Returns** a pair `(low, high)`.
- `metric` is one of `"accuracy"`, `"male_recall"`, `"female_recall"`, `"auc"`.
- **Must** respect that several images come from the same fly. Resampling flies, not images, is the usual way.

### 10. `roc_points(predictions)`

- **Returns** a table with columns `false_positive_rate, true_positive_rate`, running from (0, 0) to (1, 1), with male as the positive class.

### 11. `coverage_curve(predictions)`

What happens to accuracy if the model may decline the images it is least sure of?

- **Returns** a table with columns `coverage, accuracy`. For each coverage from 1.0 downward, keep that share of images with the most confident predictions (`p_male` furthest from 0.5) and report the forced-call accuracy on them.

### 12. `sorting_outcome(predictions, low, high)`

What the robot's piles would look like with a pair of thresholds.

- A fly is called **male** when `p_male >= high`, **female** when `p_male <= low`, and **unsure** in between. `low` must not exceed `high`. When `low` equals `high` there is no unsure band, and an image exactly at the threshold counts as male.
- **Returns** a dictionary with `n_images`, `n_called_male`, `n_called_female`, `n_unsure`, `coverage` (share called male or female), `male_pile_purity` (share of the male pile that is truly male), `female_pile_purity`, `males_in_female_pile` and `females_in_male_pile`.

---

## What the contract does not cover

Your two investigations, and everything in Part 2, are yours to design. Add any functions you like to `flysort` for them, and any modules. The contract fixes only the common path that the template notebooks walk.
