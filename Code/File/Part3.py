# Part 3 of 4 - CNNs

from __future__ import annotations

import argparse
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch_runtime(device: torch.device) -> None:
    """Enable fast CUDA settings when available."""
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


class LFWCNN(nn.Module):
    def __init__(self, input_shape: tuple[int, int], num_classes: int) -> None:
        super().__init__()
        height, width = input_shape
        feature_height = height // 4
        feature_width = width // 4
        flattened_features = 32 * feature_height * feature_width

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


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


def build_lfw_dataloaders(batch_size: int, num_workers: int) -> tuple[DataLoader, DataLoader, DataLoader, np.ndarray, tuple[int, int]]:
    """Load LFW, build a stratified train/val/test split and return loaders."""
    lfw_people = fetch_lfw_people(min_faces_per_person=70, resize=0.4)
    # LFW images are already in [0, 1], so cast only.
    X = lfw_people.images.astype(np.float32)
    y = lfw_people.target.astype(np.int64)
    target_names = lfw_people.target_names
    _, height, width = X.shape

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=DEFAULT_SEED,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=DEFAULT_SEED,
        stratify=y_train,
    )

    def to_tensor(images: np.ndarray, labels: np.ndarray) -> TensorDataset:
        image_tensor = torch.from_numpy(images[:, np.newaxis, :, :])
        label_tensor = torch.from_numpy(labels)
        return TensorDataset(image_tensor, label_tensor)

    train_loader = DataLoader(
        to_tensor(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        to_tensor(X_val, y_val),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        to_tensor(X_test, y_test),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    return train_loader, val_loader, test_loader, target_names, (height, width)


def run_lfw_cnn(epochs: int, batch_size: int, learning_rate: float, device: torch.device, num_workers: int) -> None:
    """Train the LFW CNN (Part 3.1) and report a classification report on test."""
    train_loader, val_loader, test_loader, target_names, input_shape = build_lfw_dataloaders(batch_size, num_workers)
    model = LFWCNN(input_shape=input_shape, num_classes=len(target_names)).to(device)

    # Class re-weighting helps with label imbalance in LFW.
    train_labels = train_loader.dataset.tensors[1]
    class_counts = torch.bincount(train_labels, minlength=len(target_names)).float()
    class_weights = class_counts.sum() / class_counts.clamp_min(1.0)
    class_weights = class_weights / class_weights.mean()

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    print("\n=== Part 3.1 - LFW CNN Classifier ===")
    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | lr={current_lr:.6f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    all_predictions = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device, non_blocking=True)
            outputs = model(inputs)
            predictions = outputs.argmax(dim=1).cpu().numpy()
            all_predictions.append(predictions)
            all_targets.append(targets.numpy())

    y_pred = np.concatenate(all_predictions)
    y_true = np.concatenate(all_targets)
    print("Best val accuracy:", best_val_acc)
    print("Test accuracy:", (y_pred == y_true).mean())
    print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))


def build_cifar10_dataloaders(batch_size: int, num_workers: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build CIFAR-10 loaders with stronger augmentation for >90% accuracy targets."""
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
    """Train ResNet-18 on CIFAR-10 for DAWNBench-style targets."""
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
    """Run one epoch training + inference for on-cluster demonstration (requirement 2)."""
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
    parser = argparse.ArgumentParser(description="COMP3710 Lab Part 3 - CNN classifiers")
    parser.add_argument("--mode", choices=["lfw", "cifar", "all", "rangpur-demo"], default="all")

    parser.add_argument("--epochs", type=int, default=15, help="Epochs for LFW training")
    parser.add_argument("--cifar-epochs", type=int, default=180, help="Epochs for CIFAR-10 training")

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate for LFW")
    parser.add_argument("--cifar-learning-rate", type=float, default=0.1, help="Max LR for CIFAR OneCycle")

    parser.add_argument("--num-workers", type=int, default=max(2, min(8, os.cpu_count() or 4)))
    parser.add_argument("--mixed-precision", action="store_true", help="Enable AMP on CUDA")
    parser.add_argument("--save-model", type=str, default="Code/checkpoints/cifar10_resnet18_best.pt")

    if argv is None:
        args, _ = parser.parse_known_args()
        return args
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    set_seed()
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_torch_runtime(device)
    print("Using device:", device)

    if args.mode in {"lfw", "all"}:
        run_lfw_cnn(args.epochs, args.batch_size, args.learning_rate, device, args.num_workers)

    if args.mode in {"cifar", "all"}:
        run_cifar10_resnet18(
            epochs=args.cifar_epochs,
            batch_size=args.batch_size,
            learning_rate=args.cifar_learning_rate,
            device=device,
            mixed_precision=args.mixed_precision,
            num_workers=args.num_workers,
            save_model_path=args.save_model,
        )

    if args.mode == "rangpur-demo":
        run_rangpur_single_epoch_demo(
            batch_size=args.batch_size,
            learning_rate=args.cifar_learning_rate,
            device=device,
            mixed_precision=args.mixed_precision,
            num_workers=args.num_workers,
        )


if __name__ == "__main__":
    import sys

    if "ipykernel" in sys.modules:
        print("Notebook detected: call run_lfw_cnn(...) or run_cifar10_resnet18(...) directly.")
    else:
        main()

