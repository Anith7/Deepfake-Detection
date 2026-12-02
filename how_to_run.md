# Face-Swap Image Detector

An image-only classifier that fine-tunes EfficientNet-B0 to distinguish
FaceSwap-manipulated face crops from original face crops. The project uses the
already-extracted images in the
[FaceForensics++ C23 Extracted Faces dataset on Kaggle](https://www.kaggle.com/datasets/gradientvoyager/faceforensics-c23-extracted-faces-100k).
The training loader uses only the `FaceSwap` and `Original` (or `Real`) folders;
other manipulation classes in the dataset are ignored. The complete
data-import, visualization, training,
evaluation, checkpoint, and prediction workflow is in
[deepfake_detection.ipynb](./deepfake_detection.ipynb); it does not depend on
separate project Python scripts.

This is a research baseline. Results may not generalize to other manipulation
methods, compression levels, or image sources and are not proof of authenticity.

## 1. Download the image dataset

Open the Kaggle dataset page, sign in to Kaggle, and download the dataset ZIP.
No application for the original FF++ video download or video frame extraction
is needed. The archive is about 2.65 GB; allow enough disk space for both the
ZIP and extracted images. Check and follow the dataset's listed
[CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Save the downloaded ZIP as:

```text
data/faceswap_dataset.zip
```

The notebook extracts the ZIP into `data/faceswap_dataset/` and loads
`dataset_processed_split` from there. It ignores all folders except FaceSwap
and Original/Real.

## 2. Install dependencies

- Python 3.10 or newer
- NVIDIA GPU recommended for training; CPU is supported but slower

From the project directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your NVIDIA driver
and CUDA support using the official PyTorch installation selector. Verify
`torch.cuda.is_available()` is `True` in the activated environment. Training
automatically uses CUDA when available and otherwise uses CPU.

## 3. Run the complete notebook workflow

Open [deepfake_detection.ipynb](./deepfake_detection.ipynb) in VS Code, select
the Python environment as its Jupyter kernel, and run the cells from top to
bottom. The notebook installs its dependencies, imports the ZIP, visualizes
class counts and sample images, trains on a reproducible balanced subset (1,000
per class by default), plots metrics, saves the best checkpoint, and predicts
on a selected or sample image. Reduce `MAX_TRAIN_PER_CLASS` or `EPOCHS` near the
top for a faster trial.

The notebook uses a `valid`, `val`, or `validation` split when present;
otherwise it uses `test` as its holdout split. The pretrained EfficientNet-B0
weights are downloaded on the first training run. The model score is not
calibrated, and performance on face swaps outside the training dataset is
unknown.
