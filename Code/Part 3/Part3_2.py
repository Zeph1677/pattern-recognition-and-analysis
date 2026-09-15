"""Part 3.2 standalone script: CIFAR-10 ResNet-18 and Rangpur demo mode."""

from __future__ import annotations

import argparse
import os
import time
import warnings

# Avoid OpenBLAS/MKL oversubscription in DataLoader workers on Windows.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if hasattr(torch, "set_num_interop_threads"):
        torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch_runtime(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return torch.relu(out)


class ResNet18CIFAR(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.in_channels = 64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(self.in_channels, out_channels, stride=stride)]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    total = 0
    correct = 0
    use_amp = scaler is not None and device.type == "cuda"

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item() * inputs.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == targets).sum().item()
        total += targets.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    total = 0
    correct = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        running_loss += loss.item() * inputs.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == targets).sum().item()
        total += targets.size(0)
    return running_loss / total, correct / total


def build_cifar10_dataloaders(batch_size: int, num_workers: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.20), ratio=(0.3, 3.3), value="random"),
        ]
    )
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"dtype\(\): align should be passed as Python or NumPy boolean",
            category=Warning,
        )
        train_dataset = datasets.CIFAR10(root="data", train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR10(root="data", train=False, download=True, transform=transform_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    return train_loader, val_loader, test_loader


def run_cifar10_resnet18(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    mixed_precision: bool,
    num_workers: int,
    save_model_path: str,
) -> None:
    train_loader, val_loader, test_loader = build_cifar10_dataloaders(batch_size, num_workers)
    model = ResNet18CIFAR(num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.10,
        div_factor=25.0,
        final_div_factor=1e4,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(mixed_precision and device.type == "cuda"))

    print("\n=== Part 3.2 - CIFAR-10 ResNet-18 ===")
    if device.type == "cuda":
        print(f"Mixed precision: {mixed_precision}")

    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler=scaler,
            scheduler=scheduler,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        epoch_time = time.perf_counter() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | lr={current_lr:.6f} | "
            f"time={epoch_time:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    total_train_time = time.perf_counter() - train_start

    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(os.path.dirname(save_model_path) or ".", exist_ok=True)
    torch.save(model.state_dict(), save_model_path)

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Best val accuracy: {best_val_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Total training time: {total_train_time:.1f}s")
    print(f"Best model saved to: {save_model_path}")


def run_rangpur_single_epoch_demo(
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    mixed_precision: bool,
    num_workers: int,
) -> None:
    print("\n=== Rangpur Demo: 1 Epoch Train + Inference ===")
    train_loader, _, test_loader = build_cifar10_dataloaders(batch_size, num_workers)

    model = ResNet18CIFAR(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=1,
        steps_per_epoch=len(train_loader),
        pct_start=0.10,
        div_factor=25.0,
        final_div_factor=1e4,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(mixed_precision and device.type == "cuda"))

    start_train = time.perf_counter()
    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        device,
        scaler=scaler,
        scheduler=scheduler,
    )
    train_time = time.perf_counter() - start_train

    start_infer = time.perf_counter()
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    infer_time = time.perf_counter() - start_infer

    print(f"1-epoch train loss: {train_loss:.4f}")
    print(f"1-epoch train acc: {train_acc:.4f}")
    print(f"Inference test loss: {test_loss:.4f}")
    print(f"Inference test acc: {test_acc:.4f}")
    print(f"1-epoch training time: {train_time:.1f}s")
    print(f"Full-test inference time: {infer_time:.1f}s")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COMP3710 Lab Part 3.2 - CIFAR-10 ResNet-18")
    parser.add_argument("--mode", choices=["train", "rangpur-demo"], default="train")
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=max(2, min(8, os.cpu_count() or 4)))
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--save-model", type=str, default="Code/checkpoints/cifar10_resnet18_best.pt")
    if argv is None:
        args, _ = parser.parse_known_args()
        return args
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    set_seed()
    args = parse_args(argv)
    if os.name == "nt" and args.num_workers > 0:
        print("[Warning] Windows detected: forcing --num-workers=0 to avoid DataLoader worker crashes.")
        args.num_workers = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_torch_runtime(device)
    print("Using device:", device)

    if args.mode == "train":
        run_cifar10_resnet18(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=device,
            mixed_precision=args.mixed_precision,
            num_workers=args.num_workers,
            save_model_path=args.save_model,
        )
    else:
        run_rangpur_single_epoch_demo(
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=device,
            mixed_precision=args.mixed_precision,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
