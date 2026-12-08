# AAI-521 Team 8: Plant disease classification

Final project for AAI-521 (Applied Computer Vision) at the University of San Diego.

We classify leaf images into 38 crop/disease classes. Models are trained on the color subset of PlantVillage ([Kaggle: `abdallahalidev/plantvillage-dataset`](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)), which is lab photos of single leaves on a plain background. [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) is used only as a second test set of field photos, because models that do well on PlantVillage usually drop a lot on real-world pictures. We report the two test sets separately.

PlantVillage is CC BY-NC-SA 4.0 on Kaggle, so the images (and anyone's Kaggle key) stay out of the repo.

## Team

| Person | Work |
| --- | --- |
| Francisco | Data pipeline, splits, PlantDoc cleanup, EDA (this branch) |
| Mayur | Models: baseline CNN and ResNet50 (`src/models`, `src/train.py`, `notebooks/02_train_colab.ipynb`) |
| Eric | Evaluation on the PlantVillage test split and PlantDoc |

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The CPU-only PyTorch build is enough for the data code and the notebook:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Kaggle credentials

PlantVillage is downloaded with the Kaggle API. Either export `KAGGLE_USERNAME` and `KAGGLE_KEY`, or create a token on your [Kaggle settings](https://www.kaggle.com/settings) page (API, Create New Token), save it as `~/.kaggle/kaggle.json`, and run `chmod 600` on it. Newer Kaggle clients also accept `KAGGLE_API_TOKEN` or `~/.kaggle/access_token`. Don't put the key in the repo.

To check that the credentials are found without downloading anything:

```bash
python -m src.data.download --dry-run
```

## Data

From the repo root:

```bash
python -m src.data.download
python -m src.data.splits
```

`download` puts everything under `data/raw/`, which is gitignored:

- `plantvillage/color/<class>/`: the color images only (the grayscale and segmented copies in the zip are skipped).
- `plantvillage-leaf-map.json`: leaf ids from the original PlantVillage repo ([spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset)), pinned to one commit and checked by SHA-256.
- `plantdoc/train/` and `plantdoc/test/`: PlantDoc cloned at commit `5467f60` (2,578 images).

The leaf map and PlantDoc don't need a Kaggle key. Six PlantDoc files have the same name as another file except for letter case (for example `CAR1.jpg` and `car1.jpg`). macOS and Windows can't store both, so the second one is saved as `<name>__case2.jpg` on every OS. If you cloned PlantDoc before this change, `python -m src.data.download --plantdoc-only` fixes the copy in place (about 1 MB download).

`splits` writes the files below. They are committed, so normally there is no need to rebuild them; if you do, `git diff --stat data/` should come back empty.

| File | Contents |
| --- | --- |
| `data/splits/train.csv`, `val.csv`, `test.csv` | 38,014 / 8,144 / 8,147 PlantVillage images, columns `path,label,group,fold` |
| `data/splits/plantdoc_test.csv` | 2,269 PlantDoc images in 27 classes, columns `path,label,source_split` |
| `data/plantdoc_label_map.csv` | PlantDoc to PlantVillage class mapping |
| `data/splits/*_imagelevel.csv` | The old image-level split, kept for comparison |

`data/plantdoc_excluded.csv` is an input to `splits` (see below). `python -m src.data.splits --plantdoc-only` rebuilds just the PlantDoc files and doesn't need PlantVillage. The CSVs are sorted by path, so shuffle in the DataLoader.

### PlantVillage split

Most PlantVillage leaves were photographed several times (median 4 photos per leaf), so a random image-level split puts the same leaf in train and test. With our first split, about 77% of val and test images shared a leaf with a train image. The split is now done by leaf. Each image gets a `group`: its leaf id from `leaf-map.json` when there is one (78% of images), otherwise its original file name. `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` assigns the groups to folds; folds 0-2 are test, 3-5 are val and 6-19 are train. No leaf is in more than one split, and each class is between 68% and 72% train. The `fold` column can be used for cross-validation inside train.

Two names had to be matched by hand: Apple black rot is called "Apple_Frogeye Spot" in the leaf map, and the Target Spot files named `Com.G_TgS_FL ...` are listed as `Com.G_FL ...`.

Caveats:

- Seven classes have no leaf ids (the four corn classes, healthy grape, squash powdery mildew and tomato mosaic virus), and five tomato/strawberry classes are only partly covered. In those classes repeat photos of a leaf can still land in different splits, so their test scores are probably a bit optimistic.
- The CSVs were made with scikit-learn 1.9.1. Older versions shuffle groups differently and give a different (still leaf-grouped) split.

### PlantDoc cleanup

PlantDoc was scraped from the web and has some label problems, so 309 of its 2,578 images are left out of `plantdoc_test.csv`. Each one is listed in `data/plantdoc_excluded.csv` with a reason:

- `file_name` (233): the file name points to a different disease, crop or plant, or to a symptom in a healthy folder. For example, 42 of the 116 corn rust images are named as southern rust, stripe rust or tar spot, and 57 of the 192 corn leaf blight images as gray leaf spot, bacterial leaf streak and other diseases.
- `duplicate` (34): an extra copy of a photo that is kept elsewhere with the same label.
- `conflicting_duplicate` (42): the same photo appears under different labels (33 photos, 14 of them under two different crops). We kept one copy only when the file names made the right label clear (16 photos) and dropped the rest.

Duplicates were found with MD5 and a perceptual hash, and every candidate pair was checked by eye. File names come from the original web pages, so they are a hint and not a verified label. Images with uninformative names were not checked.

In the label map, six mappings are marked `approximate` because the PlantDoc folder is broader than the PlantVillage class: apple rust, pepper leaf spot, corn leaf blight, corn rust, mosaic virus and yellow virus. Tomato spider mites has no usable PlantDoc images (both are comparison charts), and ten PlantVillage classes have no PlantDoc folder at all, so 11 classes have no field-photo test.

## Using the data

```python
from src.data.dataset import load_plantdoc, load_splits

loaders = load_splits(batch_size=32, num_workers=4)
images, labels = next(iter(loaders["train"]))  # [B, 3, 224, 224]

plantdoc = load_plantdoc(batch_size=32)
```

Training images get a random resized crop, a horizontal flip, a small rotation and color jitter. Val, test and PlantDoc images are resized to 256 on the short side and center-cropped to 224. Everything is normalized with ImageNet statistics, and EXIF rotation is applied when an image is loaded. Class indexes follow the alphabetical order in `src/data/labels.py`, so PlantDoc labels line up with the training classes. PlantDoc's own `train/` folder is test data here too, so don't train on it.

Score `test.csv` and `plantdoc_test.csv` separately and report macro-F1 and per-class recall along with accuracy, since PlantVillage is very imbalanced (citrus greening has 5,507 images, healthy potato 152). The PlantVillage test score is still a lab number; the drop on PlantDoc is the main result. To see how much the old leak inflated scores, a model can be trained on `train_imagelevel.csv` and scored on `test_imagelevel.csv`.

## Training

Training runs in Google Colab: open `notebooks/02_train_colab.ipynb` (File → Open notebook → GitHub), pick a GPU runtime and run it top to bottom. The notebook:

1. Restores the images from a dataset archive in the team's shared Drive folder (`My Drive/aai521-team8/data_raw.tar`). If the archive is not there, it downloads the data from Kaggle and creates it, which needs a Kaggle token stored as a Colab secret (`KAGGLE_API_TOKEN`, or `KAGGLE_USERNAME` and `KAGGLE_KEY`).
2. Trains each model with three seeds and writes checkpoints and predictions to the same Drive folder.
3. Builds the results tables.

Rerunning it after a disconnect skips finished runs and resumes unfinished ones. Team members who received the Drive folder as a share should add it to My Drive (right-click → Organize → Add shortcut), so the notebook finds it at `/content/drive/MyDrive/aai521-team8`.

The same commands work anywhere with a GPU, from the repo root:

```bash
python -m src.train --model scratch_cnn --seed 0                 # baseline CNN from scratch
python -m src.train --model resnet50 --seed 0                    # ImageNet ResNet50, full fine-tune
python -m src.train --model resnet50 --linear-probe --seed 0     # frozen backbone, head only
python -m src.train --model resnet50 --split image_level --seed 0  # old leaky split, for comparison
python -m src.predict --checkpoint outputs/runs/resnet50_seed0/best.pt   # rescore a checkpoint
python -m src.aggregate --runs-dir outputs/runs --out results            # mean ± std tables
```

| Model | Parameters | Setup |
| --- | --- | --- |
| `scratch_cnn` | 4.7M | Five blocks of two 3x3 conv-BN-ReLU layers and 2x2 max pooling (32 to 512 channels), global average pooling, dropout 0.3. Up to 15 epochs, learning rate 1e-3. |
| `resnet50` | 23.6M | torchvision `IMAGENET1K_V2` weights with a new 38-class head. The first epoch trains only the head; then the whole network trains with a learning rate of 1e-4 (head 1e-3). Up to 8 epochs (linear probe: 6). |

Both use AdamW (weight decay 0.05, none on biases and batch-norm weights), a one-epoch warm-up and cosine decay, label smoothing 0.1, square-root inverse-frequency class weights, and mixed precision on GPU. The epoch with the best val macro-F1 is kept, and training stops after a few epochs without improvement. Each run folder holds `config.json`, `history.csv`, `best.pt`, `last.pt`, `summary.json` and `predictions/`.

`predictions/<split>.csv` has one row per image with the true and predicted label and all 38 logits (`logit_00` to `logit_37`, in the order of `src/data/labels.py`). PlantDoc is scored twice in `metrics.json`. `plantdoc` lets the model pick any of the 38 classes. `plantdoc_27` restricts it to the 27 classes PlantDoc contains. `results/` holds the aggregated tables, which are committed; checkpoints and per-image predictions stay on Drive.

## Results

Macro-F1, mean ± standard deviation over three seeds (one seed for the linear probe). All runs were trained on a Colab L4 GPU, about 90 GPU-minutes in total.

| Model | PlantVillage test | PlantDoc (38 classes) | PlantDoc (27 classes) |
| --- | --- | --- | --- |
| Scratch CNN | 0.990 ± 0.001 | 0.141 ± 0.005 | 0.146 ± 0.003 |
| ResNet50, full fine-tune | 0.992 ± 0.001 | 0.267 ± 0.006 | 0.276 ± 0.007 |
| ResNet50, linear probe | 0.926 | 0.213 | 0.228 |

Both fully trained models are nearly perfect on PlantVillage, but on PlantDoc field photos they drop to 0.14 and 0.27. ImageNet pretraining roughly doubles the field score. A frozen ImageNet backbone (linear probe) is weaker on lab photos but still beats the scratch CNN in the field. On PlantDoc, even ResNet50 names the right crop for only 48% of images. Full tables, with accuracy, balanced accuracy, top-5 and crop accuracy, are in `results/summary.md` and `results/runs.csv`. Per-epoch curves are in `figures/training_curves.png`.

## Using the trained models

Evaluation does not require retraining. [EVALUATION.md](EVALUATION.md) is the full guide: Drive access, file formats, metric conventions and suggested analyses. Every run in `My Drive/aai521-team8/runs/<run>/` contains `best.pt` and `predictions/`, so most analysis needs only pandas and scikit-learn on a CPU runtime:

```python
import numpy as np
import pandas as pd
from scipy.special import softmax

from src.data.labels import PLANTVILLAGE_CLASSES

runs = "/content/drive/MyDrive/aai521-team8/runs"
test = pd.read_csv(f"{runs}/resnet50_seed0/predictions/test.csv")
logits = test.filter(like="logit_").to_numpy()  # shape (n_images, 38)
probabilities = softmax(logits, axis=1)
accuracy = (test["pred_idx"] == test["label_idx"]).mean()
```

`plantdoc.csv` also has `pred_27`, the prediction restricted to the 27 classes that PlantDoc contains.

To run a checkpoint on images, for example for Grad-CAM or to look at misclassified examples, restore the dataset (section 4 of the training notebook) and load the model:

```python
from src.predict import load_model_from_checkpoint, pick_device

model, checkpoint = load_model_from_checkpoint(f"{runs}/resnet50_seed0/best.pt", pick_device())
# For ResNet50, the last convolutional block is model.layer4.
# Inputs use src.data.dataset.build_transforms("test").
```

`python -m src.predict --checkpoint <run>/best.pt` rescores a checkpoint and rewrites its prediction files.

## EDA

`notebooks/01_eda.ipynb` has the exploratory analysis and takes about 25 seconds to run. It covers class balance, image size and color, repeated leaves and duplicate images, PlantDoc class counts, and previews of the transforms. The figures are also saved in `figures/`.

## Layout

```text
data/
  plantdoc_label_map.csv
  plantdoc_excluded.csv
  splits/
  raw/                (gitignored)
figures/
notebooks/01_eda.ipynb
notebooks/02_train_colab.ipynb   Colab training notebook
results/              aggregated scores (written by src.aggregate)
src/train.py          training loop, presets, checkpoints, resume
src/predict.py        predictions and metrics for val, test and PlantDoc
src/metrics.py        accuracy, macro-F1, balanced accuracy, top-5, crop accuracy
src/aggregate.py      mean ± std over seeds
src/models/
  scratch_cnn.py      baseline CNN
  factory.py          model registry (scratch_cnn, resnet50)
src/data/
  download.py         Kaggle download, leaf map, PlantDoc clone
  splits.py           splits and the PlantDoc test CSV
  dataset.py          Dataset, transforms, DataLoaders
  duplicates.py       MD5 and pHash helpers
  labels.py           class names and the PlantDoc mapping
```

## AI assistance

In line with the course policy on AI tools, we disclose that the modeling code (`src/models/`, `src/train.py`, `src/predict.py`, `src/metrics.py`, `src/aggregate.py`) and the training notebook were drafted with the help of Claude (Anthropic). The team reviewed, tested and adapted this code, and is responsible for the design choices and results reported here. Each of these source files carries a short note to the same effect.
