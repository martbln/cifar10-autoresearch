# Research Goal

Maximize `val_acc` — 10-class validation accuracy on CIFAR-10 after exactly
`BUDGET_SECONDS = 300` seconds of wall-clock training on a single GPU.

## Rules

- Modify **only** `train.py`. No other files may be changed.
- `BUDGET_SECONDS = 300` must not be changed (the metric is only fair if every
  attempt runs for the same time).
- The final printed line must be `val_acc: X.XXXX` — do not rename the metric.
- The model must be trained from scratch each run (no pretrained weights).

## Promising directions to explore

**Architecture**
- Add BatchNorm after every Conv layer — often the single biggest win on CIFAR
- Residual / skip connections
- Increase width (channels) or depth — watch training stability
- Replace MaxPool with strided Conv
- Squeeze-and-Excitation blocks

**Optimizer & LR schedule**
- Switch to AdamW (often converges faster than SGD early in training)
- Add a linear warmup (e.g. 5 epochs) followed by cosine decay
- Try Muon optimizer (SGD on updates via Newton-Schulz orthogonalisation)
- Gradient clipping

**Data augmentation**
- RandomCrop(32, padding=4) + RandomHorizontalFlip — standard CIFAR baseline
- Cutout / random erasing
- MixUp or CutMix
- Colour jitter, AutoAugment

**Training efficiency (use the budget better)**
- torch.compile(model)
- Mixed precision: torch.autocast + GradScaler
- Larger batch size with scaled LR

**Regularisation**
- Dropout before the linear classifier
- Label smoothing in CrossEntropyLoss
- StochasticDepth

## Expected improvement trajectory

| Approach | Typical val_acc (5 min, H100) |
|---|---|
| Baseline (this file) | ~60-65% |
| + BatchNorm + augmentation | ~75-80% |
| + ResNet-style + AdamW + schedule | ~85-88% |
| + compile + AMP + MixUp | ~88-92% |
