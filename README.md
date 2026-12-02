# Face-Swap Image Detector

An image classifier that distinguishes **FaceSwap-manipulated face crops** from **original/real face crops** using a fine-tuned EfficientNet-B0 model.

The project is implemented entirely in [deepfake_detection.ipynb](deepfake_detection.ipynb). It includes dataset loading, visualization, balanced sampling, training, evaluation, checkpoint saving, and single-image prediction.

> This is a research baseline. Predictions do not prove that an image is authentic or manipulated, and performance may not generalize to other manipulation methods or datasets.

## Features

- Binary classification: `FaceSwap` vs `Original/Real`
- EfficientNet-B0 transfer learning with pretrained ImageNet weights
- Reproducible balanced subset sampling
- Training and holdout-loss visualization
- Accuracy, precision, recall, F1 score, and confusion-matrix reporting
- Automatic CUDA use when available, with CPU fallback
- Checkpoint saving and single-image inference

## Model and Dataset

- **Architecture:** EfficientNet-B0
- **Input:** Face-crop images
- **Classes:** `FaceSwap` and `Original/Real`
- **Default training subset:** 1,000 images per class
- **Default training epochs:** 3
- **Default batch size:** 16
- **Checkpoint:** `models/faceswap_detector.pt`

The project uses the Kaggle [FaceForensics++ C23 Extracted Faces dataset](https://www.kaggle.com/datasets/gradientvoyager/faceforensics-c23-extracted-faces-100k).

Other manipulation classes in the dataset are ignored. The loader supports `valid`, `val`, or `validation` as the holdout split and falls back to `test`.

The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Verify its Kaggle listing and license terms before use.

## Observed Baseline

In a completed 3-epoch notebook run, the best holdout accuracy was **93.8%** at epoch 2. Exact metrics and class counts can vary when retrained because of environment, image availability, and sampling behavior.

The training output from that run included:

| Epoch | Holdout accuracy | FaceSwap precision | FaceSwap recall | FaceSwap F1 |
|---:|---:|---:|---:|---:|
| 1 | 88.8% | 85.4% | 93.6% | 89.3% |
| 2 | 93.8% | 97.0% | 90.4% | 93.6% |
| 3 | 92.8% | 92.5% | 93.2% | 92.8% |

These results are holdout metrics for this dataset only, not a guarantee of real-world performance.

## Project Structure

```text
dfdetect/
├── deepfake_detection.ipynb
├── requirements.txt
├── how_to_run.md
├── data/
│   └── IMAGE_TO_CHECK.png
└── models/
    └── faceswap_detector.pt
```

Large datasets and virtual environments are excluded by `.gitignore`.

## Requirements

- Python 3.10 or newer
- Windows, Linux, or macOS
- Jupyter support in VS Code or JupyterLab
- NVIDIA GPU recommended for training
- Internet access to download pretrained weights on the first training run

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

Replace the URL and repository name with your own GitHub values.

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux/macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU acceleration, install the PyTorch build that matches your NVIDIA driver and CUDA support using the [official PyTorch selector](https://pytorch.org/get-started/locally/).

## Dataset Setup

1. Sign in to Kaggle and download the extracted-faces dataset ZIP.
2. Save it as `data/faceswap_dataset.zip`.
3. Ensure the archive contains a split directory such as `dataset_processed_split`.

The notebook extracts the archive to:

```text
data/faceswap_dataset/
```

The archive is approximately 2.65 GB; leave enough disk space for the ZIP and extracted files.

## Run the Notebook

Open [deepfake_detection.ipynb](deepfake_detection.ipynb) in VS Code or Jupyter and select the project virtual environment as the kernel.

Run all cells from top to bottom. The notebook:

1. Imports the required libraries
2. Extracts the dataset archive
3. Loads only `FaceSwap` and `Original/Real`
4. Displays class counts and sample images
5. Creates a balanced training subset
6. Fine-tunes EfficientNet-B0
7. Evaluates the holdout split
8. Saves `models/faceswap_detector.pt`
9. Predicts a selected or sample image

For a quick trial, reduce these values near the top of the notebook:

```python
MAX_TRAIN_PER_CLASS = 1000
EPOCHS = 3
BATCH_SIZE = 16
```

## Predict on an Image

In the final notebook section, replace `None` with the path to the image you want to check:

```python
IMAGE_TO_CHECK = "data/IMAGE_TO_CHECK.png"
```

Use a JPG, PNG, or WebP image. A relative path from the project directory is recommended. Leave `IMAGE_TO_CHECK = None` only if you want to use an image from the holdout dataset.

The final score is a softmax output, not a calibrated probability.

## Reproducibility

The notebook sets a fixed random seed and balances the training classes to `MAX_TRAIN_PER_CLASS` samples per class. Training still depends on the available dataset, PyTorch version, and whether CUDA or CPU execution is used.

## Limitations

- Trained for FaceSwap images rather than every deepfake method
- Does not authenticate source, provenance, or camera metadata
- Sensitive to image quality, face alignment, compression, and crop style
- May fail on social-media crops, edited re-encodings, and methods outside the training data
- Softmax confidence scores should not be interpreted as calibrated probabilities

## License

The source code license has not been declared in this repository. Add a `LICENSE` file before applying a permissive or proprietary license.

The referenced Kaggle dataset has a separate dataset license; review and comply with [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and Kaggle's dataset terms.
