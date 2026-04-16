# ISBI – Pathology foundation model evaluation (PANDA)

This repository contains code to **extract patch / image embeddings from pathology foundation models** and evaluate them on **prostate cancer grading** (PANDA / Kaggle “Prostate Cancer Grade Assessment”) using **linear probing** and **kNN / prototypical** evaluation.

The main entrypoint is `eval.py`. A convenience script `run.sh` shows an example sweep over input resize.

## What it does

- **Loads a pretrained encoder** (currently: `UNI2`, `giga_path`, `Virchow`, `Virchow2`) via `timm` / `UNI`.
- **Builds a PANDA-style dataset** from `train.csv` + `train_images/*.tiff` using `openslide`.
- **Extracts embeddings** for train/test splits.
- **Evaluates**:
  - Linear probe (`uni.downstream.eval_patch_features.linear_probe`)
  - kNN + ProtoNet-style metrics (`uni.downstream.eval_patch_features.fewshot`)
- **Writes metrics** to `results/*.json`.

## Repository layout (top-level)

- `eval.py`: main evaluation script (feature extraction + metrics).
- `run.sh`: example runner (calls `eval.py` with common flags).
- `data_utils.py`: `PANDADataset` using `openslide` to read `.tiff` WSIs.
- `model_utils.py`: model loading helpers (UNI2 / Virchow / Virchow2 / GigaPath).
- `UNI/`: vendored UNI library (Mahmood Lab) used for `get_encoder` and downstream eval utilities.
- `timm/`: vendored `timm` (PyTorch Image Models).
- `panda-challenge/`: PANDA challenge utilities and documentation (dataset background).

## Installation

### Python environment

Tested assumptions based on the code:

- Python 3.10+ recommended
- PyTorch + torchvision
- `timm`
- `pandas`, `scikit-learn`, `tqdm`
- `opencv-python`
- `openslide-python` (+ system OpenSlide)

Example setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip

# Core deps (versions are intentionally not pinned here)
pip install torch torchvision timm pandas scikit-learn tqdm numpy opencv-python openslide-python

# Install UNI (provides `uni` package + eval helpers used by eval.py)
pip install -e UNI
```

### System dependency: OpenSlide

`data_utils.py` imports `openslide` and reads `.tiff` WSIs. You need OpenSlide installed on your system.

On RHEL/CentOS-like systems this is typically:

```bash
sudo dnf install -y openslide openslide-devel
```

(Package names can differ by distro; install the OpenSlide runtime + development libs if `openslide-python` fails to import.)

## Data preparation (PANDA)

`eval.py` currently expects a PANDA-style directory containing at least:

```text
<dataroot>/
  train.csv
  train_images/
    <image_id>.tiff
    ...
```

Notes:

- `eval.py` detects “prostate” tasks by checking whether the `--dataroot` string contains `"prostate"`.
- For prostate/PANDA it **splits `train.csv` into train/test** via `--seed` (default 42) and `test_size=0.2`.
- Images are read with OpenSlide at `level=1`, taking the full level region from `(0, 0)` and then resizing to `--resize`.

## Usage

### Run evaluation once

```bash
python eval.py \
  --model_name UNI2 \
  --resize 896 \
  --dataroot "/path/to/prostate-cancer-grade-assessment" \
  --seed 21
```

### Pruning / attention options (UNI-style forward)

`eval.py` supports passing additional flags into the encoder forward:

- `--prune`: enable pruning logic during the model forward
- `--prune_layer INT`: layer index used by pruning
- `--prune_ratio FLOAT`: ratio used by pruning
- `--use_cls_attn`: use CLS attention for pruning logic
- `--visualize`: if used with `--prune`, sets `model.visualize = True`

Example:

```bash
python eval.py \
  --model_name UNI2 \
  --resize 896 \
  --dataroot "/path/to/prostate-cancer-grade-assessment" \
  --seed 21 \
  --prune --prune_layer 3 --prune_ratio 0.6 --use_cls_attn --visualize
```

### Run the provided sweep script

`run.sh` is a simple example that calls `eval.py` with pruning flags and writes outputs to `results/`.

```bash
bash run.sh
```

If needed, edit `run.sh` to set:

- `CUDA_VISIBLE_DEVICES`
- `--dataroot`
- the resize values to sweep

## Outputs

- Metrics are written under `results/` as JSON, with filenames like:
  - `results/<model_name>_<resize>_linprobe_eval.json`
  - `results/<model_name>_<resize>__knn_eval.json`
  - `results/<model_name>_<resize>__proto_eval.json`

## Model notes

`model_utils.py` currently supports:

- `UNI2`: via `UNI/` (`uni.get_encoder(enc_name='uni2-h', ...)`)
- `giga_path`: via `timm` model name `hf_hub:prov-gigapath/prov-gigapath`
- `Virchow`, `Virchow2`: via `timm` model names `hf-hub:paige-ai/Virchow` and `hf-hub:paige-ai/Virchow2`

Some Hugging Face Hub models may require you to be logged in / have access, depending on the model’s terms.

## Acknowledgements

This repo vendors and builds on:

- **UNI** (`UNI/`): Mahmood Lab, “Towards a General-Purpose Foundation Model for Computational Pathology” (Nat Med 2024).
- **timm** (`timm/`): PyTorch Image Models.
- **PANDA challenge utilities** (`panda-challenge/`): dataset documentation and evaluation helpers.

