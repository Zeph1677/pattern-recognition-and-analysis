# Part 4 - Recognition: Task 1 - Variational Autoencoder (VAE) on OASIS brain MRIs
#
# This script is being built up incrementally. Each section corresponds to a
# commit so the Git history reflects the step-by-step construction of the
# solution, as required by the lab.
#
# Dataset: Preprocessed OASIS brain MRI slices (256x256 grayscale PNGs),
# located on the Rangpur cluster at:
#     /home/groups/comp3710/keras_png_slices_data/
# and, for local development, mirrored into the project root at:
#     <repo>/keras_png_slices_data/
#
# Only the *image* slices are needed for the VAE (it is an unsupervised
# generative model); the segmentation masks are used elsewhere (UNet task).

from __future__ import annotations

# ============================================================================
# Section 1 - Imports, configuration and reproducibility
# ============================================================================
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Default location of the extracted OASIS dataset. The lab provides it on the
# Rangpur cluster; we fall back to a local mirror in the repository root.
DEFAULT_DATA_ROOT = Path("/home/groups/comp3710/keras_png_slices_data")
LOCAL_DATA_ROOT = Path(__file__).resolve().parents[2] / "keras_png_slices_data"

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed NumPy and PyTorch so runs are reproducible."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_data_root(explicit: str | None = None) -> Path:
    """Return the OASIS data directory, preferring an explicit path.

    Order of precedence:
        1. the value passed on the command line (``--data-root``),
        2. the Rangpur cluster path ``/home/groups/comp3710/...``,
        3. a local mirror next to the repository.
    """
    if explicit is not None:
        return Path(explicit)
    if DEFAULT_DATA_ROOT.exists():
        return DEFAULT_DATA_ROOT
    return LOCAL_DATA_ROOT


def select_device(preference: str = "auto") -> torch.device:
    """Pick a computation device (CUDA when available)."""
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class VAEConfig:
    """Hyper-parameters for the VAE experiment."""

    image_size: int = 256
    latent_dim: int = 128
    batch_size: int = 64
    epochs: int = 30
    learning_rate: float = 1e-3
    beta: float = 1.0  # weight of the KL term (beta-VAE when != 1)
    num_workers: int = 0
    subset: int | None = None  # limit number of training images (for smoke tests)
