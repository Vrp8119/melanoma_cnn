# Melanoma Classification with CNN (PyTorch)

Binary classification of dermoscopic images (benign / malignant) using a custom Convolutional Neural Network built from scratch with PyTorch.

## Overview

This project implements a CNN pipeline for melanoma detection using dermoscopic images. The model is trained with clinical priorities in mind — **Recall on the malignant class is the primary metric**, since missing a melanoma is more costly than a false positive.

Final test results: **Recall 0.879 | F1 0.89 | AUC-ROC > 0.90**

## Pipeline

1. **Data Exploration** — class distribution, pixel statistics per channel (RGB), image size verification
2. **Image Enhancement** — histogram equalization analysis, normalization using train set statistics
3. **Data Augmentation** — random horizontal/vertical flip, rotation ±20°, color jitter, normalization
4. **CNN Architecture** — 3 convolutional blocks + BatchNorm + MaxPool → AdaptiveAvgPool → FC layers
5. **Training** — Weighted BCEWithLogitsLoss, Adam optimizer, ReduceLROnPlateau scheduler, early stopping
6. **Hyperparameter Search** — 4 manual configurations + Optuna optimization
7. **Evaluation** — confusion matrix, ROC curve, Recall, F1, AUC-ROC on held-out test set
8. **Explainability** — Grad-CAM visualizations on benign and malignant samples

## Architecture

```
Input (3 × 64 × 64)
    │
    ├── Block 1: Conv2d(3→16) + BatchNorm + ReLU + MaxPool2d
    ├── Block 2: Conv2d(16→32) + BatchNorm + ReLU + MaxPool2d
    ├── Block 3: Conv2d(32→64) + BatchNorm + ReLU + MaxPool2d
    │
    ├── AdaptiveAvgPool2d(4×4)
    ├── Dropout
    ├── FC(1024→128) + ReLU
    └── FC(128→1)  ← raw logit for BCEWithLogitsLoss
```

Total parameters: < 250,000

## Key Design Decisions

- **Weighted loss** (`pos_weight = n_benign / n_malignant`) to penalize false negatives on the malignant class
- **Early stopping** with patience to prevent overfitting
- **Recall prioritized** over accuracy — clinically motivated for cancer detection
- **64×64 input resolution** for computational efficiency within parameter constraints
- **Grad-CAM** to verify the model focuses on lesion irregularities, not background artifacts

## Dataset

ISIC-style dermoscopic image dataset with the following structure:

```
melanoma_train_data_benign/Benign/
melanoma_train_data_malignant/Malignant/
melanoma_test_data/test/Benign/
melanoma_test_data/test/Malignant/
```

Dataset files are not included in this repository. Place your own images following the folder structure above.

## Requirements

```bash
pip install torch torchvision optuna scikit-learn matplotlib seaborn pandas pillow
```

## Usage

```bash
jupyter notebook Melanoma_cnn.ipynb
```

Run all cells in order. Image directories must be present in the same folder as the notebook.

## Results

| Metric | Value |
|--------|-------|
| Recall (malignant) | 0.879 |
| Precision (malignant) | ~0.88 |
| F1-score | 0.89 |
| AUC-ROC | > 0.90 |
| AUC-PR | 0.94 |

879 / 1000 malignant cases correctly identified on the test set.

## Limitations

- 64×64 input resolution limits fine-grained detail capture
- Trained from scratch — transfer learning (ResNet, EfficientNet) would likely improve performance
- Model is intended as a clinical decision support tool only, not a replacement for medical diagnosis

## Future Work

- Transfer learning with pretrained architectures (ResNet18, EfficientNet-B0)
- Higher input resolution (128×128) with sufficient compute
- Cross-validation for more robust evaluation
- Class activation mapping at higher resolution

---

*Academic project — MSc in Data Science. Not for clinical use.*
