"""
CIFAR-10 image classifier — the ONLY file the agent should modify.

Baseline: tiny CNN, SGD, no augmentation, no BatchNorm.
Goal: maximize val_acc (10-class validation accuracy on CIFAR-10)
      after BUDGET_SECONDS of wall-clock training time.
"""

import time

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

BUDGET_SECONDS = 300  # 5 minutes — fixed, do not change


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 16×16
            # block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 8×8
            # block 3
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # 4×4
            # classifier
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # Data
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    transform_train = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    trainset = torchvision.datasets.CIFAR10("./data", train=True,  download=True, transform=transform_train)
    valset   = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=transform_val)

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=256, shuffle=True,  num_workers=4, pin_memory=True)
    valloader   = torch.utils.data.DataLoader(valset,   batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

    model     = Model().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    step   = 0
    epoch  = 0
    t0     = time.perf_counter()
    deadline = t0 + BUDGET_SECONDS

    while time.perf_counter() < deadline:
        model.train()
        for inputs, labels in trainloader:
            if time.perf_counter() >= deadline:
                break
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            step += 1
        epoch += 1

    # Evaluate
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, labels in valloader:
            inputs, labels = inputs.to(device), labels.to(device)
            _, predicted = model(inputs).max(1)
            correct += predicted.eq(labels).sum().item()
            total   += labels.size(0)

    val_acc = correct / total
    print(f"epochs: {epoch}")
    print(f"steps: {step}")
    print(f"elapsed_seconds: {time.perf_counter() - t0:.1f}")
    print(f"val_acc: {val_acc:.4f}")


if __name__ == "__main__":
    main()
