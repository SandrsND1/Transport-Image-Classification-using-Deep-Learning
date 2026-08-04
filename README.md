# Transport Image Classification using Deep Learning

Deep learning project for multi-class transport image classification using **PyTorch** and **ResNet**.

---

## Overview

This project trains a convolutional neural network to classify transport images into multiple categories.

The model is implemented with **PyTorch** and uses **ResNet** for feature extraction and image classification.

---

## Classes

The dataset contains seven transport categories:

- 🚗 Cars
- 🏍️ Motorcycles
- 🚲 Bikes
- ✈️ Planes
- 🚢 Ships
- 🚆 Trains
- 🛺 Auto Rickshaws

---

## Features

- Image classification using ResNet
- Dataset splitting into train / validation / test
- Model training
- Prediction on new images
- Error analysis
- Custom PyTorch Dataset/DataLoader

---

## Tech Stack

- Python 3
- PyTorch
- TorchVision
- NumPy
- Pillow

---

## Project Structure

```text
Project ML
│
├── learning.py          # Model training
├── loader.py            # Dataset loader
├── modelResNet.py       # ResNet model
├── predict.py           # Prediction script
├── split_data.py        # Dataset splitting
├── error.py             # Error analysis
│
├── dataset/             # Dataset (not included)
├── Vehicles/            # Original images (not included)
└── New vehicles/        # Prediction images (not included)
```

---

## Dataset

The dataset is **not included** in this repository because of GitHub storage limitations.

Directory structure:

```text
dataset/
    train/
    val/
    test/
```

Each split contains the following classes:

- Auto Rickshaws
- Bikes
- Cars
- Motorcycles
- Planes
- Ships
- Trains

---

## Installation

Clone the repository:

```bash
git clone https://github.com/SandrsND1/Transport-Image-Classification-using-Deep-Learning.git
cd Transport-Image-Classification-using-Deep-Learning
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Training

```bash
python learning.py
```

---

## Predict

```bash
python predict.py
```

---

## Project Pipeline

```text
Images
   │
   ▼
Dataset Split
   │
   ▼
DataLoader
   │
   ▼
ResNet
   │
   ▼
Training
   │
   ▼
Saved Model
   │
   ▼
Prediction
```

---

## Repository

The repository contains only the source code.

The following files are intentionally excluded:

- Dataset
- Trained model weights (*.pth)
- Python cache
- Temporary files

---

## Future Improvements

- Transfer Learning experiments
- EfficientNet implementation
- Vision Transformer (ViT)
- Model comparison
- Confusion Matrix visualization
- TensorBoard integration
- ONNX export

---

## License

MIT License
