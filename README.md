# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

**Course:** Introduction to Deep Learning and Generative AI Project (BSDA2001P)  
**Student Roll Number:** 24F1002781  
**Project Type:** Industrial image segmentation  
**Status:** In development

---

## 1. Project Overview

SurfaceGuard AI is a computer-vision project designed to identify and segment defects in industrial surface images. Instead of classifying an entire image as defective or non-defective, the model predicts a pixel-level mask for each supported defect category.

The current implementation is designed around four defect channels:

- `defect_a`
- `defect_b`
- `defect_c`
- `defect_d`

The project uses an encoder–decoder segmentation design inspired by U-Net. It compares three model configurations: a ResNet-34 encoder trained from random initialization, an ImageNet-pretrained ResNet-34 encoder, and an ImageNet-pretrained EfficientNet-B0 encoder.

> **Status note:** This repository documents the implementation and intended workflow. Model training, validation results, experiment tracking, and competition scores should only be reported after the corresponding runs have actually completed.

## 2. Objectives

- Build a pixel-level industrial defect segmentation pipeline.
- Compare a from-scratch model with pretrained encoder alternatives.
- Track training experiments and validation metrics using Weights & Biases (W&B).
- Generate a competition-format prediction file from a trained checkpoint.
- Keep the workflow organized and reproducible through version control and milestone-based development.

## 3. Model Configurations

| Model name | Encoder | Initialization | Purpose |
|---|---|---|---|
| `scratch_resnet34` | ResNet-34 | Random initialization | From-scratch baseline |
| `pretrained_resnet34` | ResNet-34 | ImageNet pretrained weights | Transfer-learning comparison |
| `efficientnet_b0` | EfficientNet-B0 | ImageNet pretrained weights | Alternative pretrained encoder |

The segmentation models are intended to return four output channels, one for each defect category, at the input image resolution of **128 × 800**.

Pretrained weights may need to be downloaded by `torchvision` the first time a pretrained model is initialized. A network connection may be required unless the weights are already cached locally.

## 4. Repository Structure

```text
SurfaceGuard-AI/
├── models/
│   ├── __init__.py
│   ├── scratch_resnet34.py
│   ├── pretrained_resnet34.py
│   └── efficientnet_b0.py
├── src/
│   ├── __init__.py
│   ├── train.py
│   ├── inference.py
│   └── utils.py
├── notebooks/
│   ├── milestone-1.ipynb
│   ├── milestone-2.ipynb
│   └── final_notebook.ipynb
├── reports/
│   ├── milestone-1-report.pdf
│   ├── milestone-2-report.pdf
│   └── final-report.pdf
├── outputs/                 # Generated locally; not committed
├── wandb/                   # Experiment logs; not committed
├── requirements.txt
├── .gitignore
└── README.md
```

The notebook and report filenames above are examples. Keep the filenames that actually exist in your repository and update this section when the project structure changes.

### File guide

| File | Responsibility |
|---|---|
| `models/__init__.py` | Registers the available models and exposes `get_model(name)`. |
| `models/scratch_resnet34.py` | Defines the ResNet-34 encoder–decoder model with randomly initialized encoder weights. |
| `models/pretrained_resnet34.py` | Builds the ResNet-34 segmentation model with ImageNet pretrained weights. |
| `models/efficientnet_b0.py` | Defines the EfficientNet-B0 encoder–decoder segmentation model. |
| `src/train.py` | Loads the data, creates loaders and loss, trains a selected model, evaluates validation metrics, logs to W&B, and saves the best checkpoint. |
| `src/inference.py` | Loads a saved checkpoint, tunes thresholds on validation data, predicts test masks, and writes a submission CSV. |
| `src/utils.py` | Holds configuration, data loading, RLE mask conversion, image preprocessing, augmentation, loss, and metrics. |
| `notebooks/` | Stores milestone and final notebooks used to document the analysis and project work. |
| `reports/` | Stores milestone and final written reports. |
| `requirements.txt` | Lists Python package dependencies for the project environment. |
| `.gitignore` | Excludes local environments, generated outputs, checkpoints, and other files that should not be committed. |

## 5. Data and Expected Layout

The current utility code expects the competition data directory to contain:

```text
public/
├── train.csv
├── sample_submission.csv
├── train/
│   ├── <image_id>.jpg
│   └── ...
└── test/
    ├── <image_id>.jpg
    └── ...
```

`train.csv` is expected to include `image_id`, `defect_type`, and `mask_rle` columns. The test image names are expected to match the image IDs in the sample submission.

By default, `src/utils.py` uses the Kaggle-style path:

```text
/kaggle/input/competitions/industrial-surface-defect-detection/public
```

To use a different dataset location, set `DATA_DIR` to the directory containing `train.csv`, `sample_submission.csv`, `train/`, and `test/`.

Example in PowerShell:

```powershell
$env:DATA_DIR = "D:\path\to\public"
```

The dataset is not included in this repository. Obtain it through the competition's authorized data access process and follow the competition's data-use rules.

## 6. Environment Setup

Use Python with compatible versions of PyTorch and torchvision. The exact dependencies and versions should be maintained in `requirements.txt`.

Create and activate a virtual environment from the repository root.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use the activation instructions appropriate to your machine or run the commands in Command Prompt instead.

### Linux / Kaggle

```bash
python -m pip install -r requirements.txt
```

On Kaggle, many deep-learning packages may already be installed. Check the environment and install only missing or compatible dependencies.

## 7. Training

Run commands from the repository root.

Train the from-scratch ResNet-34 model:

```bash
python -m src.train --model scratch_resnet34
```

Train the pretrained ResNet-34 model:

```bash
python -m src.train --model pretrained_resnet34
```

Train the EfficientNet-B0 model:

```bash
python -m src.train --model efficientnet_b0
```

The training script uses the model-specific settings in `RUNS`, including the number of epochs and learning rates. It evaluates on a validation split and saves the best checkpoint based on the validation F1 metric to:

```text
outputs/<model_name>.pth
```

W&B is used to log training and validation metrics. Before running, confirm that the configured W&B entity and project are accessible and authenticate using the approved W&B login or environment-variable method. **Never commit API keys or credentials to GitHub.**

Training requires the dataset and can use substantial memory, compute, and time. The script's `--help` output only verifies command-line argument parsing; it does not verify a completed training run.

## 8. Inference and Submission Generation

After training a model and confirming that its checkpoint exists, run:

```bash
python -m src.inference --model pretrained_resnet34
```

Replace the model name with another supported configuration when needed. The inference script:

1. Loads the selected checkpoint from `outputs/`.
2. Loads the dataset metadata and creates the validation split.
3. Tunes per-class probability thresholds and minimum connected-component areas on validation data.
4. Predicts masks for the test images using test-time augmentation.
5. Encodes predicted masks using run-length encoding (RLE).
6. Writes the submission file to:

```text
outputs/submission.csv
```

The optional `--hires` flag changes the ResNet max-pooling behavior. Use it only when the checkpoint was trained with the corresponding architecture setting, as described in the script. Do not enable it for a checkpoint trained with a different architecture.

The inference command cannot complete until the dataset and the selected trained checkpoint are available.

## 9. Reproducibility

For a reproducible experiment:

1. Use the same source revision and dependency versions.
2. Keep the random seed and train/validation split settings recorded.
3. Use the same dataset version and `DATA_DIR` layout.
4. Record the model name, initialization choice, epochs, learning rates, batch size, and validation metrics.
5. Preserve W&B run links or run identifiers in project reports.
6. Keep generated checkpoints and submission files backed up separately where required; they are excluded from Git by default.
7. Use meaningful Git commits and preserve milestone branches as required by the course guidelines.

The code sets a seed for Python, NumPy, and PyTorch, but exact bit-for-bit reproducibility is not guaranteed across hardware, library versions, or nondeterministic operations.

### Architecture smoke test

A small dummy-input test can check the output dimensions without loading the competition dataset:

```python
import torch
from models import get_model

model = get_model("scratch_resnet34").eval()
x = torch.randn(1, 3, 128, 800)

with torch.no_grad():
    y = model(x)

print(tuple(y.shape))  # Expected: (1, 4, 128, 800)
```

This checks a model forward pass only. It is not evidence of training quality, validation performance, or a qualifying competition score. Pretrained models may download ImageNet weights when initialized for the first time.

## 10. Git and Milestone Workflow

Follow the course's required milestone-branch policy. Work on milestone-specific changes in a branch such as `milestone-1`, commit meaningful changes, and push the branch to the remote repository. Do not delete milestone branches after merging.

Example:

```bash
git checkout main
git pull origin main
git checkout -b milestone-1

git add README.md src models notebooks reports requirements.txt .gitignore
git commit -m "Milestone 1: Document segmentation pipeline"
git push -u origin milestone-1
```

Use the paths that actually exist in your repository. Do not stage datasets, `.venv/`, secrets, or large generated checkpoints. Merge a milestone branch into `main` only according to your course workflow.

## 11. Outputs and Files Excluded from Git

The `.gitignore` excludes generated outputs, W&B files, virtual environments, Python cache files, and model checkpoint files. These files can be recreated or stored separately, but retain any artifacts required for course evaluation in the location and format specified by your instructor.

Before committing, inspect:

```bash
git status --short
```

Do not commit `.env` files, W&B API keys, passwords, private data, or local machine-specific configuration containing secrets.

## 12. Evaluation and Reporting

Use the notebooks and reports to document the actual work completed, including:

- Data exploration and preprocessing
- Model architecture and training configuration
- Validation metrics using the metrics required by the project
- Comparison of the three model configurations
- W&B run links and experiment observations
- Kaggle submission results, if submitted
- Limitations, errors encountered, and future improvements

Only include numerical results, successful runs, or competition scores that have been measured and can be supported by experiment records. Update this README as milestones are completed.

## 13. Current Limitations

- The competition dataset is not bundled with the repository.
- Training and inference require the dataset in the expected layout.
- Pretrained models may require downloading ImageNet weights.
- Training duration and memory usage depend on the available hardware.
- A successful architecture smoke test does not guarantee successful end-to-end training or a target competition score.
- This repository should be treated as in development until training, validation, and submission workflows have been executed and documented.

## 14. Author

**Student Roll Number:** 24F1002781  
**Project:** SurfaceGuard AI: Industrial Surface Anomaly Segmentation  
**Course:** Introduction to Deep Learning and Generative AI Project (BSDA2001P)

---

*This README describes the current intended implementation. Please keep it synchronized with the files, experiments, and results actually present in the repository.*
