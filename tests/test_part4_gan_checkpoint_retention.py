"""Regression coverage for bounded GAN checkpoint retention."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch


GAN_PATH = Path(__file__).resolve().parents[1] / "Code" / "Part 4" / "Part4_L3_GAN.py"


def load_gan_module():
    spec = importlib.util.spec_from_file_location("part4_gan_checkpoint_retention", GAN_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_gan_latest_checkpoint_overwrites_previous_full_state(tmp_path: Path) -> None:
    """A full resumable state must be replaced rather than accumulated each epoch."""
    gan = load_gan_module()
    generator = gan.Generator()
    discriminator = gan.Discriminator()
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4)
    latest_path = tmp_path / "checkpoint_latest.pt"

    gan.save_training_checkpoint(tmp_path, 1, generator, discriminator, opt_g, opt_d, torch.randn(9, gan.LATENT_DIM), [(1, 1.0, 1.0)], latest_path)
    gan.save_training_checkpoint(tmp_path, 2, generator, discriminator, opt_g, opt_d, torch.randn(9, gan.LATENT_DIM), [(1, 1.0, 1.0), (2, 0.9, 0.8)], latest_path)

    saved = torch.load(latest_path, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 2
    assert list(tmp_path.glob("checkpoint_*.pt")) == [latest_path]


def test_gan_checkpoint_interval_defaults_to_five_epochs(monkeypatch) -> None:
    """The default cadence must avoid unbounded full-checkpoint storage growth."""
    gan = load_gan_module()
    monkeypatch.setattr(sys, "argv", ["Part4_L3_GAN.py"])

    assert gan.parse_args().checkpoint_every == 5
