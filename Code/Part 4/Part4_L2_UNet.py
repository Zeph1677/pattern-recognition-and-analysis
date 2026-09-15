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
DATA_ROOT = ROOT / "keras_png_slices_data"
TRAIN_IMAGE_DIR = DATA_ROOT / "keras_png_slices_train"
TRAIN_MASK_DIR = DATA_ROOT / "keras_png_slices_seg_train"
VAL_IMAGE_DIR = DATA_ROOT / "keras_png_slices_validate"
VAL_MASK_DIR = DATA_ROOT / "keras_png_slices_seg_validate"
TEST_IMAGE_DIR = DATA_ROOT / "keras_png_slices_test"
TEST_MASK_DIR = DATA_ROOT / "keras_png_slices_seg_test"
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
        mask_path = mask_dir / f"seg_{image_path.name}"
        if mask_path.exists():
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


def dice_score(probabilities: torch.Tensor, target_one_hot: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    intersection = (probabilities * target_one_hot).sum(dim=(0, 2, 3))
    denominator = probabilities.sum(dim=(0, 2, 3)) + target_one_hot.sum(dim=(0, 2, 3))
    return (2.0 * intersection + eps) / (denominator + eps)


def multiclass_dice_loss(probabilities: torch.Tensor, target_one_hot: torch.Tensor) -> torch.Tensor:
    return 1.0 - dice_score(probabilities, target_one_hot).mean()


def categorical_cross_entropy(probabilities: torch.Tensor, target_one_hot: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    return -(target_one_hot * torch.log(probabilities.clamp(min=eps))).sum(dim=1).mean()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, np.ndarray]:
    model.eval()
    dice_values: list[np.ndarray] = []
    for images, target_one_hot, _ in loader:
        images = images.to(device)
        target_one_hot = target_one_hot.to(device)
        probabilities = torch.softmax(model(images), dim=1)
        dice_values.append(dice_score(probabilities, target_one_hot).cpu().numpy())
    if not dice_values:
        return 0.0, np.zeros(NUM_CLASSES, dtype=np.float32)
    stacked = np.stack(dice_values, axis=0)
    return float(stacked.mean()), stacked.mean(axis=0)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device, scaler: torch.cuda.amp.GradScaler | None = None) -> float:
    model.train()
    running_loss = 0.0
    sample_count = 0
    use_amp = scaler is not None and device.type == "cuda"
    for images, target_one_hot, _ in loader:
        images = images.to(device)
        target_one_hot = target_one_hot.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            probabilities = torch.softmax(model(images), dim=1)
            loss = categorical_cross_entropy(probabilities, target_one_hot) + multiclass_dice_loss(probabilities, target_one_hot)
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


def build_dataloaders(batch_size: int, train_limit: int | None, val_limit: int | None, test_limit: int | None) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_dataset = OasisSegmentationDataset(TRAIN_IMAGE_DIR, TRAIN_MASK_DIR, max_samples=train_limit)
    val_dataset = OasisSegmentationDataset(VAL_IMAGE_DIR, VAL_MASK_DIR, max_samples=val_limit)
    test_dataset = OasisSegmentationDataset(TEST_IMAGE_DIR, TEST_MASK_DIR, max_samples=test_limit)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, val_loader, test_loader


@torch.no_grad()
def visualize_predictions(model: nn.Module, loader: DataLoader, device: torch.device, max_items: int = 3) -> None:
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
    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COMP3710 Lab Part 4 Task 2 - UNet")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=16)
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "Temp" / "unet_oasis_best.pt")
    return parser.parse_args()


def main() -> None:
    set_seed()
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_loader, val_loader, test_loader = build_dataloaders(args.batch_size, args.train_limit, args.val_limit, args.test_limit)
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.mixed_precision and device.type == "cuda"))

    best_val_dice = -1.0
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, scaler=scaler)
        val_dice, per_class_dice = evaluate(model, val_loader, device)
        scheduler.step(val_dice)
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_dice={val_dice:.4f} | "
            f"per_class_dice={[round(float(x), 4) for x in per_class_dice]}"
        )
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), args.checkpoint)

    if args.checkpoint.exists():
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    test_dice, test_per_class_dice = evaluate(model, test_loader, device)
    print(f"Test Dice: {test_dice:.4f}")
    print("Test per-class Dice:", [round(float(x), 4) for x in test_per_class_dice])
    visualize_predictions(model, test_loader, device)


if __name__ == "__main__":
    main()