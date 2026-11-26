"""COMP3710 Part 3.2: DAWNBench-style CIFAR-10 ResNet-18.

This is a PyTorch port of the Appendix B jax-vision CIFAR ResNet hint. The
network is implemented below rather than imported from torchvision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# Appendix B (Shakes' jax-vision test_resnet_cifar.py) configuration.
APPENDIX_EPOCHS = 35
APPENDIX_BATCH_SIZE = 128
APPENDIX_WEIGHT_DECAY = 5e-4
APPENDIX_MAX_LR = 0.1
APPENDIX_WARMUP_EPOCHS = 15
APPENDIX_FINAL_DIV_FACTOR = 200.0
CIFAR10_MEAN = (0.49139968, 0.48215841, 0.44653091)
CIFAR10_STD = (0.24703223, 0.24348513, 0.26158784)
DEFAULT_SEED = 42
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPOSITORY_ROOT / "data"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_cuda(device: torch.device) -> None:
    """Enable safe CUDA throughput options; they do not change model topology."""
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def collect_run_provenance(device: torch.device) -> dict[str, str | None]:
    """Identify the exact source and runtime that produced a training artifact."""
    script_path = Path(__file__).resolve()
    try:
        git_revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_revision = None
    return {
        "script_path": str(script_path),
        "script_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
        "git_revision": git_revision,
        "working_directory": str(Path.cwd().resolve()),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the original module when torch.compile wraps it."""
    return getattr(model, "_orig_mod", model)


def configure_model_for_device(model: nn.Module, device: torch.device, channels_last: bool, compile_model: bool) -> nn.Module:
    """Apply explicit A100 throughput options without changing the ResNet-18 architecture."""
    model = model.to(device)
    if channels_last:
        if device.type != "cuda":
            raise ValueError("--channels-last requires a CUDA device")
        model = model.to(memory_format=torch.channels_last)
    if compile_model:
        if device.type != "cuda" or not hasattr(torch, "compile"):
            raise RuntimeError("--compile-model requires CUDA PyTorch with torch.compile")
        model = torch.compile(model, mode="reduce-overhead")
    return model


def move_batch(
    inputs: torch.Tensor, labels: torch.Tensor, device: torch.device, channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move a batch with the requested CUDA memory layout."""
    if channels_last:
        inputs = inputs.to(device, non_blocking=True, memory_format=torch.channels_last)
    else:
        inputs = inputs.to(device, non_blocking=True)
    return inputs, labels.to(device, non_blocking=True)


def make_train_validation_indices(dataset_size: int, validation_size: int, seed: int) -> tuple[list[int], list[int]]:
    """Create a deterministic split of the CIFAR-10 training examples."""
    if not 0 < validation_size < dataset_size:
        raise ValueError("validation size must be greater than 0 and smaller than the training dataset")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(dataset_size, generator=generator).tolist()
    return indices[validation_size:], indices[:validation_size]


class BasicBlock(nn.Module):
    """The two 3x3-convolution residual block used by ResNet-18."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return torch.relu(x + residual)


class ResNet18CIFAR(nn.Module):
    """ResNet-18 adapted for 32x32 CIFAR-10 images, built from scratch."""

    def __init__(self, num_classes: int = 10, base_channels: int = 64) -> None:
        super().__init__()
        self.in_channels = base_channels
        # Appendix B uses a 3x3, stride-1 CIFAR stem and no ImageNet max-pool.
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_channels, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(base_channels, blocks=2, stride=1)
        self.layer2 = self._make_layer(base_channels * 2, blocks=2, stride=2)
        self.layer3 = self._make_layer(base_channels * 4, blocks=2, stride=2)
        self.layer4 = self._make_layer(base_channels * 8, blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(base_channels * 8, num_classes)

    def _make_layer(self, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers: list[nn.Module] = [BasicBlock(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels
        layers.extend(BasicBlock(self.in_channels, out_channels) for _ in range(blocks - 1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.classifier(torch.flatten(self.pool(x), 1))


def build_loaders(
    data_dir: Path, batch_size: int, num_workers: int, download: bool, validation_size: int, seed: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Port the hint's normalise -> flip -> reflect-pad/crop input pipeline."""
    train_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    train_set = datasets.CIFAR10(str(data_dir), train=True, transform=train_transform, download=download)
    validation_set = datasets.CIFAR10(str(data_dir), train=True, transform=test_transform, download=download)
    test_set = datasets.CIFAR10(str(data_dir), train=False, transform=test_transform, download=download)
    train_indices, validation_indices = make_train_validation_indices(len(train_set), validation_size, seed)
    loader_options = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_options["prefetch_factor"] = 2
    evaluation_loader_options = {
        "num_workers": 0,
        "pin_memory": torch.cuda.is_available(),
    }
    return (
        DataLoader(Subset(train_set, train_indices), batch_size=batch_size, shuffle=True, **loader_options),
        DataLoader(Subset(validation_set, validation_indices), batch_size=batch_size, shuffle=False,
                   **evaluation_loader_options),
        DataLoader(test_set, batch_size=batch_size, shuffle=False, **evaluation_loader_options),
    )


def appendix_one_cycle(step: int, total_steps: int, max_lr: float, warmup_steps: int) -> float:
    """Linear One-Cycle schedule matching Appendix B's starting, peak and final rates."""
    initial_lr = max_lr / 20.0
    final_lr = max_lr / APPENDIX_FINAL_DIV_FACTOR
    if step < warmup_steps:
        return initial_lr + (max_lr - initial_lr) * (step / max(1, warmup_steps))
    # The last optimiser update is step ``total_steps - 1`` and must reach
    # the Appendix-B final rate, rather than stopping one increment early.
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps - 1))
    return max_lr + (final_lr - max_lr) * progress


def warmup_steps_for_training(total_steps: int, steps_per_epoch: int, warmup_epochs: int) -> int:
    """Convert an explicit warm-up epoch count to steps without extending it with total training length."""
    return min(total_steps, steps_per_epoch * warmup_epochs)


def train_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, criterion: nn.Module,
    device: torch.device, scaler: torch.amp.GradScaler, global_step: int, total_steps: int,
    warmup_steps: int, max_lr: float, channels_last: bool,
) -> tuple[float, float, int]:
    model.train()
    total_loss = total_correct = total_examples = 0
    for inputs, labels in loader:
        for group in optimizer.param_groups:
            group["lr"] = appendix_one_cycle(global_step, total_steps, max_lr, warmup_steps)
        inputs, labels = move_batch(inputs, labels, device, channels_last)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            logits = model(inputs)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += labels.size(0)
        global_step += 1
    return total_loss / total_examples, total_correct / total_examples, global_step


@torch.inference_mode()
def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, channels_last: bool = False,
) -> tuple[float, float]:
    model.eval()
    total_loss = total_correct = total_examples = 0
    for inputs, labels in loader:
        inputs, labels = move_batch(inputs, labels, device, channels_last)
        logits = model(inputs)
        total_loss += criterion(logits, labels).item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += labels.size(0)
    return total_loss / total_examples, total_correct / total_examples


def save_training_state(
    path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler, epoch: int, global_step: int,
    best_validation_accuracy: float, args: argparse.Namespace,
) -> None:
    """Persist all state required to resume an interrupted training allocation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": unwrap_model(model).state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "architecture": "ResNet18CIFAR implemented in Part3_2.py",
            "epoch": epoch,
            "global_step": global_step,
            "best_validation_accuracy": best_validation_accuracy,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_learning_rate": args.learning_rate,
        },
        path,
    )


def save_model_selection_checkpoint(path: Path, model: nn.Module, epoch: int, validation_accuracy: float) -> None:
    """Save the lightweight checkpoint required to evaluate the validation-selected model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": unwrap_model(model).state_dict(),
            "architecture": "ResNet18CIFAR implemented in Part3_2.py",
            "epoch": epoch,
            "best_validation_accuracy": validation_accuracy,
        },
        path,
    )


def load_model_weights(model: nn.Module, path: Path, device: torch.device) -> dict[str, object]:
    """Load weights selected by validation without restoring training-only state."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    unwrap_model(model).load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def append_metrics(path: Path, metrics: dict[str, object]) -> None:
    """Append one machine-readable record without losing earlier epoch results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(metrics, sort_keys=True) + "\n")


def should_persist_epoch(epoch: int, total_epochs: int, every: int) -> bool:
    """Keep an interruption-recovery point at a bounded epoch cadence and at completion."""
    return epoch % every == 0 or epoch == total_epochs


def run_training(args: argparse.Namespace, device: torch.device, one_epoch_only: bool = False) -> None:
    provenance = collect_run_provenance(device)
    provenance.update(
        {
            "event": "run_start",
            "mode": args.mode,
            "epochs_requested": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "warmup_epochs": args.warmup_epochs,
            "mixed_precision_requested": args.mixed_precision,
            "channels_last_requested": args.channels_last,
            "compile_model_requested": args.compile_model,
            "validation_size": args.validation_size,
            "seed": args.seed,
        }
    )
    append_metrics(args.metrics_file, provenance)
    print("Run provenance:")
    for key, value in provenance.items():
        if key != "event":
            print(f"  {key}: {value}")
    train_loader, validation_loader, test_loader = build_loaders(
        args.data_dir, args.batch_size, args.num_workers, args.download, args.validation_size, args.seed,
    )
    epochs = 1 if one_epoch_only else args.epochs
    model = configure_model_for_device(ResNet18CIFAR(), device, args.channels_last, args.compile_model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate / 20.0, momentum=0.9,
                                weight_decay=APPENDIX_WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=args.mixed_precision and device.type == "cuda")
    total_steps = args.epochs * len(train_loader)
    warmup_steps = warmup_steps_for_training(total_steps, len(train_loader), args.warmup_epochs)
    start_epoch = 1
    global_step = 0
    best_validation_accuracy = float("-inf")
    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        resume_state = torch.load(args.resume, map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(resume_state["model_state_dict"])
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        scaler.load_state_dict(resume_state.get("scaler_state_dict", {}))
        start_epoch = int(resume_state["epoch"]) + 1
        global_step = int(resume_state["global_step"])
        best_validation_accuracy = float(resume_state["best_validation_accuracy"])
        print(f"Resuming after epoch {start_epoch - 1} from: {args.resume}")

    print("\n=== COMP3710 Part 3.2: Appendix-B ResNet-18 ===")
    print(f"Device: {device} | AMP: {scaler.is_enabled()} | channels-last: {args.channels_last} | "
          f"compiled: {args.compile_model} | Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Train/validation/test examples: {len(train_loader.dataset):,}/{len(validation_loader.dataset):,}/{len(test_loader.dataset):,}")
    print(f"Schedule: {epochs} epoch(s), LR {args.learning_rate / 20:.5f} -> {args.learning_rate:.5f} -> "
          f"{args.learning_rate / APPENDIX_FINAL_DIV_FACTOR:.5f}, warm-up {args.warmup_epochs} epoch(s)")

    start = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_accuracy, global_step = train_epoch(
            model, train_loader, optimizer, criterion, device, scaler, global_step,
            total_steps, warmup_steps, args.learning_rate, args.channels_last,
        )
        epoch_seconds = time.perf_counter() - epoch_start
        validation_accuracy: float | None = None
        validation_loss: float | None = None
        if epoch % args.validate_every == 0 or epoch == epochs:
            validation_loss, validation_accuracy = evaluate(
                model, validation_loader, criterion, device, args.channels_last,
            )
            if validation_accuracy > best_validation_accuracy:
                best_validation_accuracy = validation_accuracy
                save_model_selection_checkpoint(
                    args.save_best_model, model, epoch, best_validation_accuracy,
                )
        if should_persist_epoch(epoch, epochs, args.checkpoint_every):
            save_training_state(
                args.save_last_model, model, optimizer, scaler, epoch, global_step, best_validation_accuracy, args,
            )
        if should_persist_epoch(epoch, epochs, args.metrics_every):
            append_metrics(
                args.metrics_file,
                {
                    "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                    "validation_loss": validation_loss, "validation_accuracy": validation_accuracy,
                    "epoch_seconds": epoch_seconds, "learning_rate": optimizer.param_groups[0]["lr"],
                },
            )
        validation_text = "not run" if validation_accuracy is None else f"{validation_accuracy:.4f}"
        print(f"Epoch {epoch:02d}/{epochs:02d} | train loss {train_loss:.4f} | train acc {train_accuracy:.4f} | "
              f"validation acc {validation_text} | lr {optimizer.param_groups[0]['lr']:.6f} | {epoch_seconds:.1f}s")

    train_seconds = time.perf_counter() - start
    if not one_epoch_only:
        save_training_state(args.save_model, model, optimizer, scaler, epochs, global_step, best_validation_accuracy, args)
        print(f"Final-epoch checkpoint saved to: {args.save_model}")
    if not args.save_best_model.is_file():
        raise FileNotFoundError(f"Best validation checkpoint was not created: {args.save_best_model}")
    best_checkpoint = load_model_weights(model, args.save_best_model, device)
    print(f"Evaluating validation-selected checkpoint from epoch {best_checkpoint['epoch']}: {args.save_best_model}")
    inference_start = time.perf_counter()
    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device, args.channels_last)
    inference_seconds = time.perf_counter() - inference_start
    print(f"Held-out test loss: {test_loss:.4f}")
    print(f"Held-out test accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
    print(f"Training time: {train_seconds:.1f}s | Full-test inference time: {inference_seconds:.1f}s")
    if not one_epoch_only:
        append_metrics(
            args.metrics_file,
            {"event": "final_test", "test_loss": test_loss, "test_accuracy": test_accuracy,
             "training_seconds": train_seconds, "inference_seconds": inference_seconds},
        )


def run_evaluation(args: argparse.Namespace, device: torch.device) -> None:
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    _, _, test_loader = build_loaders(
        args.data_dir, args.batch_size, args.num_workers, args.download, args.validation_size, args.seed,
    )
    model = configure_model_for_device(ResNet18CIFAR(), device, args.channels_last, args.compile_model)
    load_model_weights(model, args.checkpoint, device)
    start = time.perf_counter()
    loss, accuracy = evaluate(model, test_loader, nn.CrossEntropyLoss(), device, args.channels_last)
    print("\n=== Checkpoint inference ===")
    print(f"Held-out test loss: {loss:.4f}")
    print(f"Held-out test accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Full-test inference time: {time.perf_counter() - start:.1f}s")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COMP3710 Part 3.2 Appendix-B CIFAR-10 ResNet-18")
    parser.add_argument("--mode", choices=("train", "rangpur-demo", "evaluate"), default="train")
    parser.add_argument("--epochs", type=int, default=APPENDIX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=APPENDIX_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=APPENDIX_MAX_LR)
    parser.add_argument("--warmup-epochs", type=int, default=APPENDIX_WARMUP_EPOCHS,
                        help="Fixed number of warm-up epochs for the One-Cycle schedule.")
    parser.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd() / "checkpoints",
                        help="Directory for checkpoints and metrics. Defaults to ./checkpoints.")
    parser.add_argument("--save-model", type=Path, default=None,
                        help="Final checkpoint; defaults beneath --output-dir.")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Checkpoint evaluated by --mode evaluate; defaults to the best checkpoint.")
    parser.add_argument("--validation-size", type=int, default=5_000,
                        help="Examples held out from the CIFAR-10 training split for model selection.")
    parser.add_argument("--validate-every", type=int, default=5,
                        help="Run validation and update the best checkpoint every N epochs.")
    parser.add_argument("--checkpoint-every", type=int, default=20,
                        help="Save resumable training state every N epochs and at completion.")
    parser.add_argument("--metrics-every", type=int, default=5,
                        help="Append epoch metrics every N epochs and at completion.")
    parser.add_argument("--save-best-model", type=Path, default=None)
    parser.add_argument("--save-last-model", type=Path, default=None)
    parser.add_argument("--metrics-file", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None,
                        help="Resume a full training state saved by --save-last-model.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--mixed-precision", action="store_true", help="Use CUDA AMP when CUDA is available.")
    parser.add_argument("--channels-last", action="store_true", help="Use CUDA channels-last memory format.")
    parser.add_argument("--compile-model", action="store_true", help="Compile the CUDA model with torch.compile.")
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if it is absent from --data-dir.")
    args = parser.parse_args(argv)
    if args.save_model is None:
        args.save_model = args.output_dir / "cifar10_resnet18_final.pt"
    if args.save_best_model is None:
        args.save_best_model = args.output_dir / "cifar10_resnet18_best.pt"
    if args.save_last_model is None:
        args.save_last_model = args.output_dir / "cifar10_resnet18_last.pt"
    if args.metrics_file is None:
        args.metrics_file = args.output_dir / "cifar10_resnet18_metrics.jsonl"
    if args.checkpoint is None:
        args.checkpoint = args.save_best_model
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.warmup_epochs < 0:
        raise ValueError("epochs, batch size and learning rate must be positive; warmup epochs cannot be negative")
    if min(args.validation_size, args.validate_every, args.checkpoint_every, args.metrics_every) < 1:
        raise ValueError("validation size and epoch cadences must be positive")
    if os.name == "nt" and args.num_workers > 0:
        print("Windows detected: using num_workers=0 for stable DataLoader execution.")
        args.num_workers = 0
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_cuda(device)
    if args.mode == "evaluate":
        run_evaluation(args, device)
    else:
        run_training(args, device, one_epoch_only=args.mode == "rangpur-demo")


if __name__ == "__main__":
    main()
