<div align="center">

# Fish Recognition Project

### PyTorch-based computer vision pipeline for rockfish species classification

[![Python](https://img.shields.io/badge/Python-3.x-1f6feb?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](requirements.txt)
[![Torchvision](https://img.shields.io/badge/Torchvision-Image%20Models-0f766e?style=for-the-badge)](requirements.txt)
[![Status](https://img.shields.io/badge/Status-Prototype-f59e0b?style=for-the-badge)](scripts)

End-to-end fish image classification workflow with dataset prep, augmentation, spreadsheet-based labels, transfer learning, and local inference.

<br />

<img src="assets/hero-collage.jpg" alt="Fish Recognition Project hero collage" width="100%" />

</div>

## Overview

This repository captures the full local workflow used to build a fish-recognition model around six rockfish-related classes. It is not just a single training script. It includes the practical pipeline for:

- collecting source images
- generating augmented samples
- creating label metadata in Excel
- splitting data into train, validation, and test sets
- training an EfficientNet-B3 based model in PyTorch
- running ranked predictions against new images

The project is built around real local experimentation rather than a polished research framework, which makes it useful both as a learning repo and as a base for future cleanup.

## At A Glance

| Area | Details |
| --- | --- |
| Task | Fish species image classification |
| Backbone | `EfficientNet-B3` pretrained on ImageNet |
| Framework | PyTorch + Torchvision |
| Image Size | `512 x 512` in the metadata-based training flow |
| Current Classes | `china`, `copper`, `quillback`, `silvergray`, `tiger`, `yelloweye` |
| Split Sizes | `13,320` train, `4,440` validation, `4,440` test |
| Included Assets | scripts, checkpoints, test images, label spreadsheets |
| Excluded By Default | full raw image corpus, full augmented dataset, local virtualenv |

## Why This Repo Is Useful

- It shows an end-to-end computer vision workflow instead of only model code.
- It keeps the data-engineering steps visible, including augmentation and label generation.
- It includes saved model weights and sample images, so the project is easier to inspect and extend.
- It is small enough to clone, while still preserving the structure of the larger local dataset workflow.

## Workflow

```mermaid
flowchart LR
    A["Raw web images"] --> B["Image augmentation"]
    B --> C["Label spreadsheet creation"]
    C --> D["Train / valid / test split"]
    D --> E["EfficientNet-B3 training"]
    E --> F["Saved PyTorch checkpoints"]
    F --> G["Inference on new fish images"]
```

## Species Currently Modeled

The committed training flow is built around six classes:

| Class | Notes |
| --- | --- |
| `china` | included in final labeled pipeline |
| `copper` | included in final labeled pipeline |
| `quillback` | included in final labeled pipeline |
| `silvergray` | included in final labeled pipeline |
| `tiger` | included in final labeled pipeline |
| `yelloweye` | included in final labeled pipeline |

There is also a `black` raw-image folder locally, but it is not part of the current six-class metadata-based training setup.

## Quick Start

### 1. Clone

```bash
git clone https://github.com/crocco7575/FishRecognitionProject.git
cd FishRecognitionProject
```

### 2. Create an environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run inference

```bash
cd scripts
python inference_using_meta.py
```

By default, inference runs against:

```text
../test_images/quillback_rockfish.jpg
```

## Example Inference Output

This is a real local smoke-test result from the current project setup:

```text
Predictions for ../test_images/quillback_rockfish.jpg:
1. tiger - Confidence: 33.76%
2. yelloweye - Confidence: 31.67%
3. china - Confidence: 30.51%
4. silvergray - Confidence: 21.37%
5. copper - Confidence: 21.00%
6. quillback - Confidence: 20.83%
```

## Main Project Files

### Core scripts

| File | Purpose |
| --- | --- |
| [`scripts/final_train_using_meta.py`](scripts/final_train_using_meta.py) | main metadata-driven training script |
| [`scripts/inference_using_meta.py`](scripts/inference_using_meta.py) | loads a saved model and prints ranked predictions |
| [`scripts/image_augmentor.py`](scripts/image_augmentor.py) | generates augmented images from raw species folders |
| [`scripts/datasetcreator.py`](scripts/datasetcreator.py) | copies augmented images and builds the label spreadsheet |
| [`scripts/train_test_valid.py`](scripts/train_test_valid.py) | shuffles and splits the labeled dataset into train, valid, and test |

### Alternate / legacy experiments

| File | Notes |
| --- | --- |
| [`scripts/new_train.py`](scripts/new_train.py) | older training experiment |
| [`scripts/my_final_train.py`](scripts/my_final_train.py) | alternate training flow |
| [`scripts/train_using_meta.py`](scripts/train_using_meta.py) | related metadata-based training variant |

## Model Architecture

The current metadata-based training flow uses `torchvision.models.efficientnet_b3` with a custom classifier head:

```python
nn.Sequential(
    nn.Linear(1536, 512),
    nn.ReLU(),
    nn.Dropout(0.1),
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, num_classes)
)
```

Key training details in the main script:

- pretrained ImageNet weights
- frozen backbone layers in the current transfer-learning setup
- `AdamW` optimizer
- `BCEWithLogitsLoss`
- `1e-5` learning rate
- `1e-4` weight decay
- batch size `8`

## Dataset Pipeline

### Raw images

Local source images live under:

```text
NEWDATASET/raw_web_images/<species>/
```

### Augmentation

[`scripts/image_augmentor.py`](scripts/image_augmentor.py) creates multiple transformed variants per image using:

- horizontal flips
- affine transforms
- gaussian blur
- dropout
- resizing to `512 x 512`

Augmented images are written to:

```text
NEWDATASET/augmented_web_images/<species>/
```

### Spreadsheet labels

[`scripts/datasetcreator.py`](scripts/datasetcreator.py) builds an `image_labels.xlsx` file where the first column is the filename and the remaining columns represent one-hot-style species labels using `X`.

### Train / validation / test split

[`scripts/train_test_valid.py`](scripts/train_test_valid.py) shuffles and splits the dataset into:

- 60% train
- 20% validation
- 20% test

Current spreadsheet row counts:

- train: `13,320`
- validation: `4,440`
- test: `4,440`

## Repository Layout

```text
FishRecognitionProject/
├── assets/
│   └── hero-collage.jpg
├── models/
│   ├── my_model.pth
│   └── trained_rockfish_model_1.pth
├── NEWDATASET/
│   └── finalDataset/
│       ├── image_labels.xlsx
│       ├── train/image_labels.xlsx
│       ├── valid/image_labels.xlsx
│       └── test/image_labels.xlsx
├── scripts/
├── test_images/
├── requirements.txt
└── README.md
```

## Notes On Data Size

The original local project folder is much larger than what belongs in a normal GitHub repo.

| Local Asset | Approximate Size |
| --- | --- |
| full project folder | `6.5 GB` |
| full dataset area | `4.0 GB` |
| local virtualenv | `2.5 GB` |

Because of that, this repo intentionally keeps the following in version control:

- code
- model checkpoints
- sample test images
- label spreadsheets
- README and assets

And it intentionally leaves out the following by default:

- full raw web-image collection
- full augmented image corpus
- split dataset image files
- local environment files

If the full dataset is published later, better options would be Git LFS, release assets, Hugging Face, Kaggle, or separate dataset storage.

## Tech Stack

- Python
- PyTorch
- Torchvision
- Pandas
- NumPy
- Pillow
- OpenCV
- ImgAug
- scikit-learn
- OpenPyXL

## Roadmap

- convert the scripts into a reusable package or CLI
- replace hard-coded paths with config or arguments
- add stronger evaluation metrics and visual reports
- document reproducible dataset assembly
- improve class balance and prediction quality
- add notebook-based analysis or experiment tracking

## Author

Built by Cameron Rocco and published at [crocco7575/FishRecognitionProject](https://github.com/crocco7575/FishRecognitionProject).
