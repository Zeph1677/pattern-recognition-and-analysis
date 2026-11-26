# Part 4 of 4 - Recognition
# Task 3: Minimal GAN baseline for OASIS brain MRI slices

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
TRAIN_IMAGE_DIR = DATA_ROOT / "keras_png_slices_train"
DEFAULT_SEED = 42
LATENT_DIM = 128


def set_seed(seed: int = DEFAULT_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class OasisImageDataset(Dataset):
    def __init__(self, image_dir: Path, max_samples: int | None = None) -> None:
        self.files = sorted(image_dir.glob("*.png"))
        if max_samples is not None:
            self.files = self.files[:max_samples]
        if not self.files:
            raise FileNotFoundError(f"No PNG files found in {image_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = Image.open(self.files[index]).convert("L")
        array = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(array).unsqueeze(0)


class Generator(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 16 * 16)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(z.size(0), 256, 16, 16)
        return self.net(x)


class Discriminator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(256 * 16 * 16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_dataloader(data_root: Path, batch_size: int, max_samples: int | None) -> DataLoader:
    dataset = OasisImageDataset(data_root / "keras_png_slices_train", max_samples=max_samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)


def train_one_epoch(generator: Generator, discriminator: Discriminator, loader: DataLoader, opt_g: torch.optim.Optimizer, opt_d: torch.optim.Optimizer, device: torch.device) -> tuple[float, float]:
    bce = nn.BCEWithLogitsLoss()
    generator.train()
    discriminator.train()
    g_running = 0.0
    d_running = 0.0
    sample_count = 0

    for real_images in loader:
        real_images = real_images.to(device)
        batch_size = real_images.size(0)
        sample_count += batch_size

        real_targets = torch.ones((batch_size, 1), device=device)
        fake_targets = torch.zeros((batch_size, 1), device=device)

        opt_d.zero_grad(set_to_none=True)
        real_logits = discriminator(real_images)
        fake_images = generator(torch.randn(batch_size, LATENT_DIM, device=device)).detach()
        fake_logits = discriminator(fake_images)
        d_loss = bce(real_logits, real_targets) + bce(fake_logits, fake_targets)
        d_loss.backward()
        opt_d.step()

        opt_g.zero_grad(set_to_none=True)
        generated = generator(torch.randn(batch_size, LATENT_DIM, device=device))
        g_loss = bce(discriminator(generated), real_targets)
        g_loss.backward()
        opt_g.step()

        d_running += d_loss.item() * batch_size
        g_running += g_loss.item() * batch_size

    return g_running / max(1, sample_count), d_running / max(1, sample_count)


@torch.no_grad()
def sample_images(generator: Generator, device: torch.device, output_path: Path, noise: torch.Tensor, n: int = 9) -> None:
    generator.eval()
    images = generator(noise[:n].to(device)).cpu().numpy()[:, 0]
    side = int(np.sqrt(n))
    fig, axes = plt.subplots(side, side, figsize=(8, 8))
    index = 0
    for row in range(side):
        for col in range(side):
            axes[row, col].imshow(images[index], cmap="gray")
            axes[row, col].axis("off")
            index += 1
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_losses(history: list[tuple[int, float, float]], output_path: Path) -> None:
    epochs, generator_losses, discriminator_losses = zip(*history)
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(epochs, generator_losses, label="Generator loss")
    axis.plot(epochs, discriminator_losses, label="Discriminator loss")
    axis.set(xlabel="Epoch", ylabel="BCE loss", title="GAN training losses")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_training_checkpoint(
    checkpoint_dir: Path,
    epoch: int,
    generator: Generator,
    discriminator: Discriminator,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    fixed_noise: torch.Tensor,
    history: list[tuple[int, float, float]],
    checkpoint_path: Path | None = None,
) -> Path:
    """Save all state needed to resume from an epoch with acceptable samples."""
    if checkpoint_path is None:
        checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pt"
    checkpoint = {
        "epoch": epoch,
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "optimizer_g_state_dict": opt_g.state_dict(),
        "optimizer_d_state_dict": opt_d.state_dict(),
        "fixed_noise": fixed_noise.detach().cpu(),
        "history": history,
        "rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def load_training_checkpoint(
    checkpoint_path: Path,
    generator: Generator,
    discriminator: Discriminator,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, list[tuple[int, float, float]], torch.Tensor]:
    """Restore a checkpoint and return the epoch, history, and fixed visualization noise."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    opt_g.load_state_dict(checkpoint["optimizer_g_state_dict"])
    opt_d.load_state_dict(checkpoint["optimizer_d_state_dict"])
    # ``map_location=device`` moves every serialized tensor to CUDA, but the
    # CPU and CUDA RNG APIs both accept CPU ByteTensors for their state.
    torch.set_rng_state(checkpoint["rng_state"].cpu())
    if device.type == "cuda" and "cuda_rng_state_all" in checkpoint:
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_state_all"]])
    return int(checkpoint["epoch"]), list(checkpoint["history"]), checkpoint["fixed_noise"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COMP3710 Lab Part 4 Task 3 - GAN")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT if DATA_ROOT.exists() else ROOT / "keras_png_slices_data")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional diagnostic cap; omit for full-split training")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "Temp" / "gan_oasis")
    parser.add_argument("--checkpoint-every", type=int, default=5, help="Retain a full milestone checkpoint every N epochs; the latest state is still saved every epoch")
    parser.add_argument("--resume", type=Path, default=None, help="Resume generator, discriminator, optimizers, history, and fixed noise from a checkpoint")
    return parser.parse_args()


def main() -> None:
    set_seed()
    args = parse_args()
    if args.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be at least 1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    loader = build_dataloader(args.data_root, args.batch_size, args.max_samples)

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=args.learning_rate, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.learning_rate, betas=(0.5, 0.999))

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    fixed_noise = torch.randn(9, LATENT_DIM)
    history: list[tuple[int, float, float]] = []
    start_epoch = 1
    if args.resume is not None:
        if not args.resume.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        resumed_epoch, history, fixed_noise = load_training_checkpoint(
            args.resume, generator, discriminator, opt_g, opt_d, device
        )
        start_epoch = resumed_epoch + 1
        print(f"Resumed from {args.resume} at epoch {resumed_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        g_loss, d_loss = train_one_epoch(generator, discriminator, loader, opt_g, opt_d, device)
        history.append((epoch, g_loss, d_loss))
        print(f"Epoch {epoch:02d} | g_loss={g_loss:.4f} | d_loss={d_loss:.4f}")
        latest_checkpoint = save_training_checkpoint(
            args.checkpoint_dir,
            epoch,
            generator,
            discriminator,
            opt_g,
            opt_d,
            fixed_noise,
            history,
            args.checkpoint_dir / "checkpoint_latest.pt",
        )
        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            checkpoint_path = save_training_checkpoint(
                args.checkpoint_dir, epoch, generator, discriminator, opt_g, opt_d, fixed_noise, history
            )
            print(f"Saved milestone checkpoint: {checkpoint_path}")
        sample_images(generator, device, args.checkpoint_dir / f"samples_epoch_{epoch:03d}.png", fixed_noise)
        print(f"Updated resumable checkpoint: {latest_checkpoint}")

    torch.save(generator.state_dict(), args.checkpoint_dir / "generator.pt")
    torch.save(discriminator.state_dict(), args.checkpoint_dir / "discriminator.pt")
    np.savetxt(args.checkpoint_dir / "loss_history.csv", np.asarray(history), delimiter=",", header="epoch,generator_loss,discriminator_loss", comments="")
    plot_losses(history, args.checkpoint_dir / "loss_curve.png")
    sample_images(generator, device, args.checkpoint_dir / "samples.png", fixed_noise)
    print(f"Saved checkpoints, fixed-noise samples and loss curve to: {args.checkpoint_dir}")


if __name__ == "__main__":
    main()
