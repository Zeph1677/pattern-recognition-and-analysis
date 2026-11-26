# Part 4 of 4 - Recognition
# Task 2: UNet segmentation for OASIS brain MRI slices

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "keras_png_slices_data"
NUM_CLASSES = 4
DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pair_image_mask_files(image_dir: Path, mask_dir: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(image_dir.glob("*.png")):
        # OASIS releases use either `seg_<image-name>` or
        # `case_001_...` paired with `seg_001_...`; accept both layouts.
        suffix = image_path.name.removeprefix("case_")
        candidates = (mask_dir / f"seg_{image_path.name}", mask_dir / f"seg_{suffix}")
        mask_path = next((candidate for candidate in candidates if candidate.exists()), None)
        if mask_path is not None:
            pairs.append((image_path, mask_path))
    if not pairs:
        raise FileNotFoundError(f"No image-mask pairs were found in {image_dir} and {mask_dir}")
    return pairs


class OasisSegmentationDataset(Dataset):
    def __init__(self, image_dir: Path, mask_dir: Path, max_samples: int | None = None) -> None:
        self.pairs = pair_image_mask_files(image_dir, mask_dir)
        if max_samples is not None:
            self.pairs = self.pairs[:max_samples]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.pairs[index]
        image = Image.open(image_path).convert("L")
        mask = Image.open(mask_path).convert("L")
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        mask_array = np.asarray(mask, dtype=np.uint8)
        class_map = (mask_array // 85).astype(np.int64)
        image_tensor = torch.from_numpy(image_array).unsqueeze(0)
        mask_index_tensor = torch.from_numpy(class_map)
        mask_one_hot_tensor = torch.nn.functional.one_hot(mask_index_tensor, num_classes=NUM_CLASSES).permute(2, 0, 1).float()
        return image_tensor, mask_one_hot_tensor, mask_index_tensor


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = torch.nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = NUM_CLASSES, base_channels: int = 32) -> None:
        super().__init__()
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = DownBlock(base_channels, base_channels * 2)
        self.down2 = DownBlock(base_channels * 2, base_channels * 4)
        self.down3 = DownBlock(base_channels * 4, base_channels * 8)
        self.bottleneck = DownBlock(base_channels * 8, base_channels * 16)
        self.up1 = UpBlock(base_channels * 16, base_channels * 8)
        self.up2 = UpBlock(base_channels * 8, base_channels * 4)
        self.up3 = UpBlock(base_channels * 4, base_channels * 2)
        self.up4 = UpBlock(base_channels * 2, base_channels)
        self.outc = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


def soft_dice_score(probabilities: torch.Tensor, target_one_hot: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    intersection = (probabilities * target_one_hot).sum(dim=(0, 2, 3))
    denominator = probabilities.sum(dim=(0, 2, 3)) + target_one_hot.sum(dim=(0, 2, 3))
    return (2.0 * intersection + eps) / (denominator + eps)


def multiclass_dice_loss(probabilities: torch.Tensor, target_one_hot: torch.Tensor) -> torch.Tensor:
    return 1.0 - soft_dice_score(probabilities, target_one_hot).mean()


def categorical_cross_entropy(logits: torch.Tensor, target_one_hot: torch.Tensor) -> torch.Tensor:
    """Compute cross-entropy from raw logits while retaining one-hot Dice targets."""
    return torch.nn.functional.cross_entropy(logits, target_one_hot.argmax(dim=1))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, np.ndarray]:
    """Compute dataset-level hard DSC after argmax, not a batch-average soft surrogate."""
    model.eval()
    intersections = torch.zeros(NUM_CLASSES, dtype=torch.float64)
    predicted_sizes = torch.zeros(NUM_CLASSES, dtype=torch.float64)
    target_sizes = torch.zeros(NUM_CLASSES, dtype=torch.float64)
    for images, target_one_hot, _ in loader:
        images = images.to(device)
        target_one_hot = target_one_hot.to(device)
        prediction = model(images).argmax(dim=1)
        target = target_one_hot.argmax(dim=1)
        for class_index in range(NUM_CLASSES):
            predicted_class = prediction == class_index
            target_class = target == class_index
            intersections[class_index] += (predicted_class & target_class).sum().item()
            predicted_sizes[class_index] += predicted_class.sum().item()
            target_sizes[class_index] += target_class.sum().item()
    if target_sizes.sum() == 0:
        return 0.0, np.zeros(NUM_CLASSES, dtype=np.float32)
    scores = ((2.0 * intersections + 1e-7) / (predicted_sizes + target_sizes + 1e-7)).numpy()
    return float(scores.mean()), scores.astype(np.float32)


def foreground_dsc_target_met(per_class_dice: np.ndarray, threshold: float = 0.9) -> bool:
    """Return whether every required foreground class (1--3) strictly exceeds DSC threshold."""
    return bool(np.all(per_class_dice[1:NUM_CLASSES] > threshold))


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device, scaler: torch.cuda.amp.GradScaler | None = None) -> float:
    model.train()
    running_loss = 0.0
    sample_count = 0
    use_amp = scaler is not None and device.type == "cuda"
    for images, target_one_hot, _ in loader:
        images = images.to(device)
        target_one_hot = target_one_hot.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
            loss = categorical_cross_entropy(logits, target_one_hot) + multiclass_dice_loss(probabilities, target_one_hot)
        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        running_loss += loss.item() * images.size(0)
        sample_count += images.size(0)
    return running_loss / max(1, sample_count)


def build_dataloaders(data_root: Path, batch_size: int, train_limit: int | None, val_limit: int | None, test_limit: int | None) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_dataset = OasisSegmentationDataset(data_root / "keras_png_slices_train", data_root / "keras_png_slices_seg_train", max_samples=train_limit)
    val_dataset = OasisSegmentationDataset(data_root / "keras_png_slices_validate", data_root / "keras_png_slices_seg_validate", max_samples=val_limit)
    test_dataset = OasisSegmentationDataset(data_root / "keras_png_slices_test", data_root / "keras_png_slices_seg_test", max_samples=test_limit)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, val_loader, test_loader


@torch.no_grad()
def visualize_predictions(model: nn.Module, loader: DataLoader, device: torch.device, output_path: Path, max_items: int = 3) -> None:
    model.eval()
    images_batch, _, target_index_batch = next(iter(loader))
    images_batch = images_batch.to(device)
    predictions = torch.softmax(model(images_batch), dim=1).argmax(dim=1).cpu().numpy()
    images = images_batch.cpu().numpy()[:, 0]
    targets = target_index_batch.numpy()
    items = min(max_items, len(images))
    fig, axes = plt.subplots(items, 3, figsize=(12, 4 * items))
    if items == 1:
        axes = np.expand_dims(axes, axis=0)
    for index in range(items):
        axes[index, 0].imshow(images[index], cmap="gray")
        axes[index, 0].set_title("Input MRI")
        axes[index, 1].imshow(targets[index], cmap="tab10", vmin=0, vmax=NUM_CLASSES - 1)
        axes[index, 1].set_title("Ground Truth")
        axes[index, 2].imshow(predictions[index], cmap="tab10", vmin=0, vmax=NUM_CLASSES - 1)
        axes[index, 2].set_title("Prediction")
        for axis in axes[index]:
            axis.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COMP3710 Lab Part 4 Task 2 - UNet")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT if DATA_ROOT.exists() else ROOT / "keras_png_slices_data", help="Directory containing keras_png_slices_* folders")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None, help="Optional debugging cap; omit for the required full test set")
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "Temp" / "unet_oasis_best.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "Temp" / "part4_unet")
    parser.add_argument("--inference-only", action="store_true", help="Load --checkpoint and run the required test-set demonstration without training")
    return parser.parse_args()


def main() -> None:
    set_seed()
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, test_loader = build_dataloaders(args.data_root, args.batch_size, args.train_limit, args.val_limit, args.test_limit)
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.mixed_precision and device.type == "cuda"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val_dice = -1.0
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history: list[tuple[int, float, float, *tuple[float, ...]]] = []

    if args.inference_only:
        if not args.checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    for epoch in range(1, 0 if args.inference_only else args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, scaler=scaler)
        val_dice, per_class_dice = evaluate(model, val_loader, device)
        history.append((epoch, train_loss, val_dice, *[float(x) for x in per_class_dice]))
        scheduler.step(val_dice)
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_dice={val_dice:.4f} | "
            f"per_class_dice={[round(float(x), 4) for x in per_class_dice]}"
        )
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), args.checkpoint)

    if args.checkpoint.exists() and not args.inference_only:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    test_dice, test_per_class_dice = evaluate(model, test_loader, device)
    print(f"Test Dice: {test_dice:.4f}")
    print("Test per-class Dice:", [round(float(x), 4) for x in test_per_class_dice])
    foreground_dice = test_per_class_dice[1:NUM_CLASSES]
    print("Required foreground (classes 1-3) mean DSC:", f"{float(foreground_dice.mean()):.4f}")
    if not foreground_dsc_target_met(test_per_class_dice):
        print("WARNING: the assignment target (>0.9 discrete DSC for each foreground class 1-3) has not yet been met.")
    if history:
        np.savetxt(args.output_dir / "training_history.csv", np.asarray(history), delimiter=",", header="epoch,train_loss,val_mean_dsc,dsc_class_0,dsc_class_1,dsc_class_2,dsc_class_3", comments="")
    np.savetxt(args.output_dir / "test_dsc_per_class.csv", test_per_class_dice[None, :], delimiter=",", header="class_0,class_1,class_2,class_3", comments="")
    visualize_predictions(model, test_loader, device, args.output_dir / "test_predictions.png")
    print(f"Saved test DSC and inference visualisation to: {args.output_dir}")


if __name__ == "__main__":
    main()
