# Fish Recognition Project

This project trains and runs a computer vision model for identifying rockfish species from images. It uses an EfficientNet-B3 backbone, a custom classification head, and a dataset pipeline that goes from raw collected images to augmentation, labeling, train/validation/test splitting, training, and inference.

The repository is organized to show the full workflow that was used locally:

- collect raw fish images by species
- generate augmented training data
- build label spreadsheets
- split the dataset into train, validation, and test sets
- train an EfficientNet-based classifier
- run inference on new fish photos

## Species Covered

The current labeled training workflow is built around these six classes:

- `china`
- `copper`
- `quillback`
- `silvergray`
- `tiger`
- `yelloweye`

There is also a `black` folder in the raw image collection, but it is not part of the final six-class training pipeline used by the metadata-based scripts in this repository.

## Project Highlights

- EfficientNet-B3 transfer learning with ImageNet pretrained weights
- Multi-label style spreadsheet-driven annotations
- Dataset augmentation with `imgaug` and OpenCV
- Automated train/validation/test split generation
- Saved PyTorch model weights for local inference
- Example test images included for quick smoke testing

## Repository Layout

```text
FishRecognitionProject/
├── models/
│   ├── my_model.pth
│   └── trained_rockfish_model_1.pth
├── NEWDATASET/
│   ├── finalDataset/
│   │   ├── train/
│   │   │   └── image_labels.xlsx
│   │   ├── valid/
│   │   │   └── image_labels.xlsx
│   │   └── test/
│   │       └── image_labels.xlsx
│   └── raw_web_images/ and augmented_web_images/  # kept local, not committed in full
├── scripts/
│   ├── datasetcreator.py
│   ├── final_train_using_meta.py
│   ├── image_augmentor.py
│   ├── inference_using_meta.py
│   ├── my_final_train.py
│   ├── new_train.py
│   ├── train_test_valid.py
│   └── train_using_meta.py
├── test_images/
│   ├── china_rockfish.jpg
│   ├── copper.jpg
│   ├── lingcod.jpg
│   ├── quillback_rockfish.jpg
│   ├── Red_rockfish.jpg
│   └── yelloweye.jpg
├── requirements.txt
└── README.md
```

## Dataset Pipeline

The training workflow in this project is centered on local image folders and Excel-based annotations.

### 1. Raw image collection

Species images are stored under `NEWDATASET/raw_web_images/<species>/`.

### 2. Image augmentation

[`scripts/image_augmentor.py`](scripts/image_augmentor.py) creates 100 augmented images per source image using:

- horizontal flips
- affine transforms
- gaussian blur
- dropout
- resize to `512 x 512`

The generated files are written to `NEWDATASET/augmented_web_images/<species>/`.

### 3. Metadata creation

[`scripts/datasetcreator.py`](scripts/datasetcreator.py) copies augmented images into `NEWDATASET/finalDataset/` and writes an `image_labels.xlsx` file where each row contains:

- image filename
- one-hot style species labels using `X`

### 4. Train/validation/test split

[`scripts/train_test_valid.py`](scripts/train_test_valid.py) shuffles the labeled dataset and splits it into:

- 60% train
- 20% validation
- 20% test

The resulting metadata-based split currently contains:

- train: `13,320` labeled rows
- validation: `4,440` labeled rows
- test: `4,440` labeled rows

Only the split label spreadsheets are committed here by default. The full image dataset stays local because it is several gigabytes in size.

## Model Architecture

The main training and inference scripts use a custom `RockfishModel` built on top of `torchvision.models.efficientnet_b3`.

Key details:

- pretrained ImageNet EfficientNet-B3 backbone
- frozen backbone layers during the metadata-based training flow
- custom classifier head:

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

The metadata-based training script uses:

- image size: `512 x 512`
- batch size: `8`
- optimizer: `AdamW`
- learning rate: `1e-5`
- weight decay: `1e-4`
- loss: `BCEWithLogitsLoss`

## Main Scripts

### [`scripts/final_train_using_meta.py`](scripts/final_train_using_meta.py)

Primary metadata-driven training script.

What it does:

- loads label spreadsheets from the split dataset folders
- builds PyTorch datasets and dataloaders
- initializes EfficientNet-B3 transfer learning model
- trains on the training set
- evaluates on validation and test sets
- saves weights to `models/trained_rockfish_model_1.pth`

### [`scripts/inference_using_meta.py`](scripts/inference_using_meta.py)

Inference script for running predictions on a single image.

What it does:

- loads class labels from the test metadata spreadsheet
- restores the saved model weights
- preprocesses an input image
- prints ranked predictions and confidence scores

### [`scripts/image_augmentor.py`](scripts/image_augmentor.py)

Builds augmented images from raw source folders using OpenCV and `imgaug`.

### [`scripts/datasetcreator.py`](scripts/datasetcreator.py)

Creates a label spreadsheet after copying augmented images into the final dataset folder.

### [`scripts/train_test_valid.py`](scripts/train_test_valid.py)

Shuffles labeled data and creates train, validation, and test folder splits.

### Legacy / alternate scripts

The following scripts appear to represent earlier or alternate training experiments:

- [`scripts/new_train.py`](scripts/new_train.py)
- [`scripts/my_final_train.py`](scripts/my_final_train.py)
- [`scripts/train_using_meta.py`](scripts/train_using_meta.py)

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/crocco7575/FishRecognitionProject.git
cd FishRecognitionProject
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running Inference

From the `scripts/` directory:

```bash
cd scripts
python inference_using_meta.py
```

By default, the script tests against:

```text
../test_images/quillback_rockfish.jpg
```

A local smoke test in the project environment produced output in this format:

```text
Predictions for ../test_images/quillback_rockfish.jpg:
1. tiger - Confidence: 33.76%
2. yelloweye - Confidence: 31.67%
3. china - Confidence: 30.51%
4. silvergray - Confidence: 21.37%
5. copper - Confidence: 21.00%
6. quillback - Confidence: 20.83%
```

## Training

From the `scripts/` directory:

```bash
cd scripts
python final_train_using_meta.py
```

This script expects:

- split dataset folders under `../NEWDATASET/finalDataset/`
- an `image_labels.xlsx` file inside each split folder
- write access to `../models/`

## Notes On Data And GitHub

The local project folder is much larger than what should normally be committed directly to GitHub.

- local project size: about `6.5 GB`
- local dataset size: about `4.0 GB`
- local virtual environment size: about `2.5 GB`

Because of that, this repository is set up to keep the source code, model checkpoints, example test images, and label spreadsheets in version control while leaving the full raw and augmented dataset out of the default commit.

If you want to publish the entire dataset later, a better path would be:

- Git LFS for selected large assets
- a release asset bundle
- a separate dataset repository
- Kaggle, Hugging Face, or cloud storage hosting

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

## Future Improvements

- convert the scripts into a reusable package or CLI
- move hard-coded paths into a config file or command-line arguments
- add evaluation metrics beyond simple thresholded accuracy
- add a notebook or report showing training history and confusion analysis
- support more species and improve class balance
- add reproducible dataset download instructions

## Author

Built by Cameron Rocco. Published at [crocco7575/FishRecognitionProject](https://github.com/crocco7575/FishRecognitionProject).
