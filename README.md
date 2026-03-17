# CIFAR-10 Autoresearch Demo

CIFAR-10 image classification — a drop-in replacement for `karpathy/autoresearch`
that runs on NightResearch.app with no changes to the platform.

## How it works

Same loop as the original autoresearch:

1. Agent edits `train.py`
2. Training runs for exactly **5 minutes** on the GPU
3. `val_acc` is extracted from stdout
4. If improved → keep; else → revert
5. Repeat ~10-15 times overnight

**Metric**: `val_acc` (10-class CIFAR-10 validation accuracy, 0–1, **maximize**)

**Baseline**: ~60-65% (tiny CNN, SGD, no augmentation)
**Expected ceiling after one night**: ~88-92%

## Setup

### 1. Create the GitHub repo

The repo **must be named `autoresearch`** (platform requirement):

```
https://github.com/<your-username>/autoresearch
```

Push these files to the `main` branch.

### 2. Connect to NightResearch.app

Create a new project with these settings:

| Field | Value |
|---|---|
| Run command | `python train.py` |
| Setup command | `pip install torchvision --quiet` |
| Metric source | stdout regex |
| Metric regex | `val_acc: ([0-9.]+)` |
| Metric direction | maximize |
| Editable paths | `train.py` |
| Blocked paths | `data/**` |
| Experiment engine | `autoresearch_agent` |
| Timeout (seconds) | `420` |

### 3. Run

Launch the experiment. The first attempt downloads CIFAR-10 (~170 MB) then trains.
Subsequent attempts reuse the cached data.

## Local test (optional)

Requires PyTorch + torchvision, GPU recommended:

```bash
python train.py
```

Expected output:
```
device: cuda
epochs: 12
steps: 2350
elapsed_seconds: 300.2
val_acc: 0.6214
```
