# 🌿 Plant Disease Detection with Deep Learning

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow 2.19.1](https://img.shields.io/badge/TensorFlow-2.19.1-FF6F00?logo=tensorflow&logoColor=white)
![CNN](https://img.shields.io/badge/Model-CNN-2E7D32)
![Deep Learning](https://img.shields.io/badge/Field-Deep%20Learning-6F42C1)

How much can a leaf photo tell us about a plant's health? Our team built a
convolutional neural network that classifies RGB leaf photos into **38 crop and
disease categories**, including healthy plants. The project began as a team
mini project for **Deep Learning and Computer Vision** and now includes a
command-line workflow for auditing the data, training the CNN, evaluating it,
and making predictions.

## Table of Contents

[Overview](#project-overview) · [Features](#features) · [Installation](#installation) ·
[Dataset](#dataset) · [Model](#model-architecture) · [Training](#training) ·
[Evaluation](#evaluation) · [Prediction](#prediction) · [Screenshots](#screenshots) ·
[Project Structure](#project-structure) · [Grade](#academic-achievement) ·
[Team](#project-team) · [Recommendation Letter](#recommendation-letter) ·
[Acknowledgements](#acknowledgements)

## Project Overview

The model learns to distinguish crop and disease combinations from leaf images.
The coursework notebook records the original experiment. For new runs, use
the Python workflow below, which keeps the five-block CNN and evaluates a
validation-selected checkpoint on a separate group-based holdout.

## Features

- Dataset audit with SHA-256 deduplication and source-image grouping.
- Seeded training with a saved Keras checkpoint, class mapping, and run metadata.
- Training and validation curves, per-class metrics, and a majority-class baseline.
- Single-image prediction with the new checkpoint or the original local H5 model.

## Installation

Use Python 3.11 and run these commands from the project root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Download the [New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
and place its labeled `train/` and `valid/` folders under
`Plant_Disease_Dataset/`. Use `--dataset` if you keep them elsewhere.

## Dataset

| Local inventory | Count |
| --- | ---: |
| JPEGs in the original `train/` folder | 70,295 |
| JPEGs in the original `valid/` folder | 17,572 |
| Redundant byte-identical copies | 26 |
| Linked source-image groups | 45,819 |
| Crop and disease classes | 38 |

Six identical images appear in both original folders. The pipeline pools the
labeled folders, collapses exact copies by SHA-256, and groups recognized
variants by filename UUID or the corn-rust original/flip naming convention.
It assigns whole source groups to **approximately 80% training, 10% validation,
and 10% test** within each class. Demo images in `test/test/` are available for
prediction.

The audit checks the folder schema, label coverage, JPEG signatures, and
linked-label consistency. JPEG decoding during training and evaluation catches
unreadable image content. Images are resized to **128 × 128 RGB**. The model
scales pixels to **[0, 1]**, and sorted class-folder names map labels to integer
indices. Class weights stay at their defaults given the fairly balanced raw
image counts.

## Model Architecture

| Stage | Configuration |
| --- | --- |
| Input | 128 × 128 × 3 RGB with in-model pixel scaling |
| Convolution blocks | Five blocks, each with two 3 × 3 ReLU convolutions and 2 × 2 max pooling |
| Filters per block | 32 → 64 → 128 → 256 → 512 |
| Classifier | Dropout (0.25), flatten, 1,500-unit ReLU dense layer, dropout (0.4) |
| Output | Softmax over the 38 classes in the supplied dataset |

## Training

```sh
python plant_disease.py audit --dataset Plant_Disease_Dataset
python plant_disease.py train --dataset Plant_Disease_Dataset --output runs/cnn-42
```

Defaults are Adam at `0.0001`, sparse categorical cross-entropy, batch size 32,
up to 10 epochs, seed 42, and deterministic TensorFlow operations. Validation
loss selects the checkpoint and controls early stopping and learning-rate
reduction. Each run writes `trained_model.keras`, `metadata.json` with class
order, preprocessing, aggregate split counts and fingerprints,
`training_hist.json`, and green/orange accuracy and loss charts.

## Evaluation

The pipeline reloads the validation-selected checkpoint and scores it on the
held-out groups. `test_metrics.json` includes accuracy, macro and weighted
precision, recall and F1, per-class results, and confusion matrices. A baseline
that always predicts the most common training class is evaluated on the same
images. Compare macro F1 across the two models and inspect the training and
validation curves for signs of overfitting. Reserve the holdout for final
reporting.

Filename grouping can miss near-duplicates with unrelated identifiers, and
this holdout cannot establish performance on field photographs. The presentation
describes a 15-epoch experiment with an independent test score. The available
coursework notebook records 10 epochs and computes its classification report
on validation images. The presentation's test score and the revised pipeline's
performance have yet to be independently reproduced.

## Prediction

Keep `metadata.json` beside the new checkpoint.

```sh
python plant_disease.py predict Plant_Disease_Dataset/test/test/TomatoYellowCurlVirus5.JPG \
  --model runs/cnn-42/trained_model.keras
```

For the original local H5 model, use the legacy mode.

```sh
python plant_disease.py predict Plant_Disease_Dataset/test/test/TomatoYellowCurlVirus5.JPG \
  --model trained_model.h5 --legacy
```

Legacy mode uses the original notebook's nearest-neighbor resize, raw RGB
pixels, and recorded class order. The original checkpoint's training-time
pixel scaling remains uncertain. [`DLCV_Test_file.ipynb`](DLCV_Test_file.ipynb)
demonstrates legacy inference in a Jupyter-compatible kernel.

## Screenshots

These figures come from the coursework report's 15-epoch experiment. New runs
produce their own curves in the run directory.

| Training and validation accuracy | Training and validation loss |
| --- | --- |
| ![Coursework training and validation accuracy curves](files%20%282%29/fig_accuracy.png) | ![Coursework training and validation loss curves](files%20%282%29/fig_loss.png) |

## Project Structure

| Path | Purpose |
| --- | --- |
| [`dataset.py`](dataset.py) | Image inventory, duplicate detection, and grouped splits |
| [`plant_disease.py`](plant_disease.py) | Data loading, CNN training, evaluation, and prediction CLI |
| [`legacy_classes.json`](legacy_classes.json) | Class order for the original H5 checkpoint |
| [`DLCV_Train.ipynb`](DLCV_Train.ipynb) | Original coursework training notebook |
| [`DLCV_Test_file.ipynb`](DLCV_Test_file.ipynb) | Legacy prediction notebook |
| [`requirements.txt`](requirements.txt) and [`tests/`](tests/) | Pinned dependencies and regression checks |
| `files (2)/` | Coursework report source and figures |

The dataset, local H5 checkpoint, generated runs, and recommendation letter are
excluded from normal Git staging. Review staged files and confirm permission
to redistribute coursework assets before publishing.

## Academic Achievement

| | |
| --- | --- |
| **Grade** | **1.0 (Excellent)** |
| **Course** | Deep Learning and Computer Vision |
| **Project type** | Team Mini Project |

## Project Team

We developed this project collaboratively as part of the coursework.

1. Mutyam Bhargav Reddy
2. Kedarnath Balabolu
3. Rohit Purushottam Sorte
4. Sai Teja Pottigari
