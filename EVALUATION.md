# Evaluation guide

How to evaluate the trained models without retraining them. Model training is described in the README and in `notebooks/02_train_colab.ipynb`.

## 1. Get access to the shared Drive folder

Everything the evaluation needs is in the Google Drive folder `aai521-team8`, which is shared with the team.

1. Open the share link, then right-click the folder → **Organize → Add shortcut** → **My Drive**.
2. In Colab, mount Drive. The folder then appears at `/content/drive/MyDrive/aai521-team8`.

```python
from google.colab import drive
drive.mount("/content/drive")
ROOT = "/content/drive/MyDrive/aai521-team8"
```

| Path | Contents |
| --- | --- |
| `runs/<run>/best.pt` | Trained weights (best validation macro-F1) |
| `runs/<run>/predictions/` | Per-image predictions and scores (section 2) |
| `runs/<run>/history.csv` | Per-epoch training and validation metrics |
| `results/` | Aggregated tables, also committed to the repo |
| `data_raw.tar` | Dataset archive: PlantVillage color + PlantDoc |

Runs: `scratch_cnn_seed0`, `scratch_cnn_seed1`, `scratch_cnn_seed2`, `resnet50_seed0`, `resnet50_seed1`, `resnet50_seed2`, `resnet50_lp_seed0` (the linear probe).

## 2. Prediction files

Each run has `predictions/val.csv`, `test.csv` and `plantdoc.csv`, with one row per image:

| Column | Meaning |
| --- | --- |
| `path` | Image path relative to the repo root |
| `label`, `label_idx` | True class (name and index) |
| `pred`, `pred_idx` | Predicted class: argmax over all 38 classes |
| `correct` | `pred_idx == label_idx` |
| `pred_27`, `pred_27_idx` | PlantDoc only: the best class among the 27 that PlantDoc contains |
| `logit_00` … `logit_37` | Raw model scores, in the class order of `src/data/labels.py` |

Each run also has `<split>_per_class.csv` (precision, recall, F1 and support per class) and `metrics.json` (accuracy, macro-F1, balanced accuracy, top-5 and crop accuracy for `val`, `test`, `plantdoc` and `plantdoc_27`).

```python
import pandas as pd
from scipy.special import softmax
from src.data.labels import PLANTVILLAGE_CLASSES

test = pd.read_csv(f"{ROOT}/runs/resnet50_seed0/predictions/test.csv")
probabilities = softmax(test.filter(like="logit_").to_numpy(), axis=1)
```

## 3. Conventions

- **Main metric: macro-F1**, the unweighted mean of per-class F1. PlantVillage is imbalanced (5,507 citrus-greening images vs 152 healthy potato), so accuracy alone hides weak small classes. Report accuracy and balanced accuracy next to it.
- **Two test sets, reported separately:** the PlantVillage `test` split (lab photos) and `plantdoc` (field photos). The PlantDoc drop is the main finding.
- **PlantDoc is scored two ways:** across all 38 classes (`pred`) and restricted to its 27 classes (`pred_27`). Scores are computed over the classes present in the test set.
- **Seeds:** report mean ± standard deviation over the three seeds. The linear probe has one seed.

## 4. Analysis on a CPU runtime

These need only the prediction files: pandas, scikit-learn and matplotlib on a free Colab CPU runtime.

- Confusion matrices for test and PlantDoc (`sklearn.metrics.confusion_matrix`).
- Per-class recall and F1: which diseases fail in the field?
- Crop errors vs disease errors: the crop is the part of the class name before `___`.
- Model comparison on the same images: McNemar's test on the `correct` columns of two runs.
- Calibration: confidence (max softmax probability) vs accuracy.

## 5. Analysis with images (Grad-CAM, example errors)

Restore the dataset first, as in section 4 of the training notebook (`tar -xf data_raw.tar -C data/` inside the repo), then load a checkpoint:

```python
from src.data.dataset import build_transforms
from src.predict import load_model_from_checkpoint, pick_device

model, checkpoint = load_model_from_checkpoint(f"{ROOT}/runs/resnet50_seed0/best.pt", pick_device())
transform = build_transforms("test")  # resize 256, center crop 224, ImageNet normalization
# Grad-CAM target layer: model.layer4 for ResNet50, model.features[-1][3] (last convolution) for the scratch CNN
```

`python -m src.predict --checkpoint <run>/best.pt` rescores a checkpoint and rewrites its prediction files.

## 6. Where to put the work

Put the evaluation in `notebooks/03_evaluation.ipynb` on its own branch and open a pull request into `main`. Save figures to `figures/` so the report and slides can use them.
