# Part 4 of 4 - Recognition
# Task 1: Variational Autoencoder (VAE) for OASIS brain MRI slices

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = ROOT / "data" / "keras_png_slices_data"
DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_data_root(explicit: str | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    # Support both this repository's data/ layout and the cluster's direct layout.
    return DEFAULT_DATA_ROOT if DEFAULT_DATA_ROOT.exists() else ROOT / "keras_png_slices_data"


def select_device(preference: str = "auto") -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class VAEConfig:
    image_size: int = 256
    latent_dim: int = 64
    batch_size: int = 16
    epochs: int = 10
    learning_rate: float = 1e-3
    beta: float = 1.0
    num_workers: int = 2
    max_samples: int | None = 512


def list_png_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.png"))


class OasisImageDataset(Dataset):
    def __init__(self, root: Path, split: str, max_samples: int | None = None) -> None:
        self.image_dir = root / f"keras_png_slices_{split}"
        self.files = list_png_files(self.image_dir)
        if max_samples is not None:
            self.files = self.files[:max_samples]
        if not self.files:
            raise FileNotFoundError(f"No PNG files found in {self.image_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = Image.open(self.files[index]).convert("L")
        array = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(array).unsqueeze(0)


class Encoder(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(256 * 16 * 16, latent_dim)
        self.fc_logvar = nn.Linear(256 * 16 * 16, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.flatten(self.features(x))
        return self.fc_mu(features), self.fc_logvar(features)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 16 * 16)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(z.size(0), 256, 16, 16)
        return self.decoder(x)


class VAE(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        noise = torch.randn_like(std)
        return mu + noise * std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decoder(z)
        return reconstruction, mu, logvar


def vae_loss(reconstruction: torch.Tensor, target: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float) -> torch.Tensor:
    reconstruction_loss = nn.functional.mse_loss(reconstruction, target, reduction="mean")
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return reconstruction_loss + beta * kl_loss


@torch.no_grad()
def evaluate(
    model: VAE,
    loader: DataLoader,
    device: torch.device,
    beta: float,
    mixed_precision: bool = False,
) -> float:
    model.eval()
    running = 0.0
    count = 0
    use_amp = mixed_precision and device.type == "cuda"
    for images in loader:
        images = images.to(device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            reconstruction, mu, logvar = model(images)
            loss = vae_loss(reconstruction, images, mu, logvar, beta)
        running += loss.item() * images.size(0)
        count += images.size(0)
    return running / max(1, count)


def train_one_epoch(
    model: VAE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    beta: float,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    model.train()
    running = 0.0
    count = 0
    use_amp = scaler is not None and device.type == "cuda"
    for images in loader:
        images = images.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            reconstruction, mu, logvar = model(images)
            loss = vae_loss(reconstruction, images, mu, logvar, beta)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        running += loss.item() * images.size(0)
        count += images.size(0)
    return running / max(1, count)


def build_dataloaders(root: Path, batch_size: int, num_workers: int, max_samples: int | None) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_dataset = OasisImageDataset(root, "train", max_samples=max_samples)
    val_dataset = OasisImageDataset(root, "validate", max_samples=max_samples)
    test_dataset = OasisImageDataset(root, "test", max_samples=max_samples)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader


@torch.no_grad()
def visualize_reconstructions(model: VAE, loader: DataLoader, device: torch.device, output_path: Path, max_items: int = 6) -> None:
    model.eval()
    images = next(iter(loader)).to(device)
    reconstruction, _, _ = model(images)
    items = min(max_items, images.size(0))
    fig, axes = plt.subplots(items, 2, figsize=(8, 3 * items))
    if items == 1:
        axes = np.expand_dims(axes, axis=0)
    for index in range(items):
        axes[index, 0].imshow(images[index, 0].cpu().numpy(), cmap="gray")
        axes[index, 0].set_title("Input")
        axes[index, 1].imshow(reconstruction[index, 0].cpu().numpy(), cmap="gray")
        axes[index, 1].set_title("Reconstruction")
        for axis in axes[index]:
            axis.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def visualize_manifold(model: VAE, loader: DataLoader, device: torch.device, output_path: Path) -> None:
    """Project posterior means to two dimensions; each point is one test MRI slice."""
    model.eval()
    latent_vectors: list[np.ndarray] = []
    for images in loader:
        mu, _ = model.encoder(images.to(device))
        latent_vectors.append(mu.cpu().numpy())
    latent = np.concatenate(latent_vectors, axis=0)
    coordinates = PCA(n_components=2, random_state=DEFAULT_SEED).fit_transform(latent)
    fig, axis = plt.subplots(figsize=(7, 6))
    scatter = axis.scatter(coordinates[:, 0], coordinates[:, 1], c=np.arange(len(coordinates)), cmap="viridis", s=18)
    axis.set(title="VAE latent manifold (PCA of posterior means)", xlabel="Principal component 1", ylabel="Principal component 2")
    fig.colorbar(scatter, ax=axis, label="Test-slice order")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COMP3710 Lab Part 4 Task 1 - VAE")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--max-samples", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "Temp" / "part4_vae")
    return parser.parse_args()


def main() -> None:
    set_seed()
    args = parse_args()
    data_root = resolve_data_root(args.data_root)
    device = select_device(args.device)
    print("Using device:", device)
    print("Data root:", data_root)

    train_loader, val_loader, test_loader = build_dataloaders(data_root, args.batch_size, args.num_workers, args.max_samples)
    model = VAE(args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.mixed_precision and device.type == "cuda"))

    best_val_loss = float("inf")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "vae_oasis_best.pt"
    history: list[tuple[int, float, float]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, args.beta, scaler=scaler)
        val_loss = evaluate(model, val_loader, device, args.beta, mixed_precision=args.mixed_precision)
        history.append((epoch, train_loss, val_loss))
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint)

    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location=device))

    test_loss = evaluate(model, test_loader, device, args.beta, mixed_precision=args.mixed_precision)
    print(f"Test loss: {test_loss:.4f}")
    np.savetxt(args.output_dir / "loss_history.csv", np.asarray(history), delimiter=",", header="epoch,train_loss,val_loss", comments="")
    visualize_reconstructions(model, test_loader, device, args.output_dir / "reconstructions.png")
    visualize_manifold(model, test_loader, device, args.output_dir / "latent_manifold.png")
    print(f"Saved checkpoint, loss history, reconstructions and manifold to: {args.output_dir}")


if __name__ == "__main__":
    main()
