"""Part 3.1 standalone script: LFW CNN classifier."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Avoid OpenBLAS/MKL oversubscription in DataLoader workers on Windows.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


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


class LFWCNN(nn.Module):
    def __init__(self, input_shape: tuple[int, int], num_classes: int) -> None:
        super().__init__()
        height, width = input_shape
        feature_height = height // 4
        feature_width = width // 4
        flattened_features = 32 * feature_height * feature_width

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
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


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    total = 0
    correct = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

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


def build_criterion(labels: torch.Tensor, num_classes: int) -> nn.CrossEntropyLoss:
    """Build inverse-frequency sparse cross-entropy for the imbalanced LFW split."""
    class_counts = torch.bincount(labels, minlength=num_classes).float()
    class_weights = class_counts.sum() / class_counts.clamp_min(1.0)
    class_weights /= class_weights.mean()
    return nn.CrossEntropyLoss(weight=class_weights)


def build_lfw_dataloaders(batch_size: int, num_workers: int) -> tuple[DataLoader, DataLoader, DataLoader, np.ndarray, tuple[int, int]]:
    lfw_people = fetch_lfw_people(min_faces_per_person=70, resize=0.4)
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


def append_metrics(path: Path, metrics: dict[str, float | int | str]) -> None:
    """Append an LFW training record without discarding earlier epoch evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(metrics, sort_keys=True) + "\n")


def run_lfw_cnn(args: argparse.Namespace, device: torch.device) -> None:
    train_loader, val_loader, test_loader, target_names, input_shape = build_lfw_dataloaders(
        args.batch_size, args.num_workers,
    )
    model = LFWCNN(input_shape=input_shape, num_classes=len(target_names)).to(device)

    train_labels = train_loader.dataset.tensors[1]
    criterion = build_criterion(train_labels, num_classes=len(target_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    print("\n=== Part 3.1 - LFW CNN Classifier ===")
    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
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
            args.save_best_model.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": best_state,
                    "epoch": epoch,
                    "best_validation_accuracy": best_val_acc,
                    "input_shape": input_shape,
                    "num_classes": len(target_names),
                },
                args.save_best_model,
            )
        append_metrics(
            args.metrics_file,
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "validation_loss": val_loss,
                "validation_accuracy": val_acc,
                "learning_rate": current_lr,
            },
        )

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
    test_accuracy = float((y_pred == y_true).mean())
    report = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
    print("Best val accuracy:", best_val_acc)
    print("Test accuracy:", test_accuracy)
    print(report)
    args.report_file.parent.mkdir(parents=True, exist_ok=True)
    args.report_file.write_text(report, encoding="utf-8")
    append_metrics(
        args.metrics_file,
        {
            "event": "final_test",
            "best_validation_accuracy": best_val_acc,
            "test_accuracy": test_accuracy,
            "classification_report": str(args.report_file),
        },
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COMP3710 Lab Part 3.1 - LFW CNN")
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Training epochs. The LFW CNN needs substantially more than 15 epochs to converge.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd() / "checkpoints" / "part3_1",
        help="Directory for checkpoints, JSONL metrics, and the final classification report.",
    )
    parser.add_argument("--save-best-model", type=Path, default=None)
    parser.add_argument("--metrics-file", type=Path, default=None)
    parser.add_argument("--report-file", type=Path, default=None)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers. Use 0 on Windows to avoid worker crash due to OpenBLAS memory contention.",
    )
    if argv is None:
        args, _ = parser.parse_known_args()
    else:
        args = parser.parse_args(argv)
    if args.save_best_model is None:
        args.save_best_model = args.output_dir / "lfw_cnn_best.pt"
    if args.metrics_file is None:
        args.metrics_file = args.output_dir / "lfw_cnn_metrics.jsonl"
    if args.report_file is None:
        args.report_file = args.output_dir / "lfw_cnn_classification_report.txt"
    return args


def main(argv: list[str] | None = None) -> None:
    set_seed()
    args = parse_args(argv)
    if os.name == "nt" and args.num_workers > 0:
        print("[Warning] Windows detected: forcing --num-workers=0 to avoid DataLoader worker crashes.")
        args.num_workers = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_torch_runtime(device)
    print("Using device:", device)
    run_lfw_cnn(args, device)


if __name__ == "__main__":
    main()
