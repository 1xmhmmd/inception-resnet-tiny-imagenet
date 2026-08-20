# Inception-ResNet for Tiny ImageNet

A custom image-classification project that combines **Inception-style multi-scale feature extraction** with **ResNet-inspired residual connections**, followed by systematic experiments on optimization, regularization, normalization, dropout, early stopping, and architecture search.

The project was developed as an academic deep-learning assignment and later extended with a compact **EfficientNet-inspired model using depthwise-separable convolutions, Squeeze-and-Excitation (SE) attention, and SiLU activations**.

> **Academic project — Tiny ImageNet / PyTorch**

## Highlights

- Custom Inception module with parallel convolutional paths.
- Residual projection/skip connection around each Inception block.
- Tiny ImageNet classification with 200 classes.
- Data augmentation using reflection padding, random crop, horizontal flip, rotation, and color jitter.
- Experiments with learning-rate strategies and scheduling.
- L2 regularization / weight-decay experiments.
- Batch Normalization and Dropout comparisons.
- Early stopping based on validation loss.
- Ray Tune + ASHA architecture search in the original experiment.
- An additional compact EfficientNet-inspired architecture with depthwise-separable convolution and SE channel attention.

## Architecture

### Custom Inception-Residual model

```text
RGB image (64x64)
       │
       ▼
┌──────────────────────────┐
│ Inception-Residual Block │
│  ├─ 1×1 path             │
│  ├─ 3×3 reduced path     │
│  ├─ 5×5 reduced path     │
│  └─ residual projection  │
└──────────────────────────┘
       │
     MaxPool
       │
       ▼
┌──────────────────────────┐
│ Inception-Residual Block │
└──────────────────────────┘
       │
     MaxPool
       │
       ▼
┌──────────────────────────┐
│ Inception-Residual Block │
└──────────────────────────┘
       │
     MaxPool
       │
       ▼
   Fully Connected Head
       │
       ▼
   200-class logits
```

The original implementation used 1×1, 3×3, and 5×5-style parallel paths with 1×1 reduction layers before the larger convolutions. Each block then adds a learned 1×1 projection of the input through a residual connection.

### Efficient-SE extension

```text
Input
  │
Stem Conv + BN + SiLU
  │
Depthwise Separable Conv
  │
SE Attention
  │
Depthwise Separable Conv
  │
SE Attention
  │
       ...
  │
Adaptive Average Pooling
  │
Dropout
  │
Linear classifier
  │
200 classes
```

## Dataset

The experiments use **Tiny ImageNet**, with 200 object classes and 64×64 RGB images.

The dataset is **not included in this repository** because it is large. Download it separately and pass its root directory to the training script.

Expected structure:

```text
path/to/tiny-imagenet-200/
├── train/
├── val/
│   ├── images/
│   └── val_annotations.txt
└── words.txt
```

## Data augmentation

The main experiment used the following training transformations:

- Reflection padding by 4 pixels
- Random 64×64 crop
- Random horizontal flip (p=0.5)
- Random rotation (±10°)
- Color jitter
- ImageNet normalization

Validation uses tensor conversion and ImageNet normalization without random augmentation.

## Experiments

The academic work explored the effect of several training choices.

### 1. Learning rate

Multiple fixed and scheduled learning-rate strategies were compared. The report concludes that the selected scheduling strategy improved convergence compared with the less effective aggressive decay strategy.

### 2. L2 regularization

A broad weight-decay sweep was followed by a finer search. The report selected **0.001** as the useful value in the refined experiment because it provided a good balance between validation performance and overfitting control.

### 3. Batch Normalization and Dropout

The experiments compared:

- No BatchNorm + no Dropout
- BatchNorm only
- BatchNorm + Dropout from 0.1 to 0.5

The report selected **Dropout = 0.2** based primarily on validation loss, while noting that the 0.1 configuration had slightly higher accuracy in that comparison.

### 4. Early stopping

Training was stopped when validation loss failed to improve for five consecutive epochs. The report states that the selected Inception-Residual model reached approximately **47% Top-1** and **72% Top-5** accuracy in the reported experiment.

### 5. Architecture search

The original notebook used Ray Tune with ASHA-style early pruning. The searched parameters included:

```python
num_blocks  = [2, 3, 4]
base_filters = [32, 64, 96]
k3           = [3, 5]
k5           = [5, 7, 9]
fc_arch      = [
    [1024, 512],
    [1024, 512, 256],
    [512, 256],
    [2048, 1024, 512],
]
```

The report states that the selected architecture outperformed the earlier fixed architecture, but the exact final score is presented in the original report figure rather than as a numeric value in the text.

### 6. Efficient-SE extension

The extension replaces standard convolutional blocks with depthwise-separable convolutions and adds SE channel attention. The reported model contains **423,752 parameters** and achieved:

| Metric | Reported result |
|---|---:|
| Validation loss | **1.9336** |
| Validation Top-1 accuracy | **52.47%** |
| Macro F1 | **51.88%** |
| Top-5 accuracy | **77.69%** |

These numbers are the results reported by the original academic experiment; the refactored code in `src/` should be treated as the maintainable repository version and should be re-run before claiming exact reproduction.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── requirements-tuning.txt
├── .gitignore
├── configs/
│   ├── inception_resnet.yaml
│   └── efficient_se.yaml
├── src/
│   ├── data.py
│   ├── evaluate.py
│   ├── metrics.py
│   ├── train.py
│   ├── tune.py
│   └── models/
│       ├── inception_resnet.py
│       └── efficient_se.py
├── notebooks/
│   ├── 01_inception_resnet_experiments_original.ipynb
│   └── 02_efficient_se_experiment_original.ipynb
├── results/
├── docs/
│   └── academic_report.pdf
└── scripts/
    ├── train.sh
    └── train.ps1
```

## Installation

Create a virtual environment:

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For the original Ray Tune / Netron experiments:

```bash
pip install -r requirements-tuning.txt
```

## Training

From the repository root:

```bash
python -m src.train --data-dir "C:/path/to/tiny-imagenet-200"
```

On Windows PowerShell you can also use:

```powershell
.\scripts\train.ps1 "C:\path\to\tiny-imagenet-200"
```

The best checkpoint and training history are written under `results/run/`.

## Evaluation

After training:

```bash
python -m src.evaluate `
  --data-dir "C:/path/to/tiny-imagenet-200" `
  --checkpoint "results/run/best_model.pt"
```

## Important reproducibility note

The original notebooks contain machine-specific absolute Windows paths and experimental cells that were designed for local Jupyter execution. They are preserved under `notebooks/` as historical academic material.

The code under `src/` is the cleaned, reusable version intended for GitHub. **The historical metrics in this README are not a guarantee that a fresh run will produce identical values**, because GPU, PyTorch, random seeds, training order, and the exact original experiment state can affect results.

## What this project demonstrates

This project demonstrates practical experience with:

- PyTorch model design
- CNN architecture design
- Inception-style multi-scale feature extraction
- Residual learning
- Depthwise-separable convolution
- Squeeze-and-Excitation attention
- Data augmentation
- Optimization and learning-rate scheduling
- Regularization
- Batch Normalization and Dropout
- Early stopping
- Model evaluation with Top-1, Top-5 and Macro F1
- Neural architecture search with Ray Tune

## Academic context

This repository is based on a university deep-learning / multimedia assignment. The original report is included in `docs/academic_report.pdf` for transparency and context.

## License

No open-source license is currently declared. If you want other people to legally reuse the code, add a license after confirming that your course/group project permits redistribution.
