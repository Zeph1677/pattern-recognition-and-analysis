"""Regression coverage for Part 4 evaluation and GAN recovery artifacts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNET_PATH = PROJECT_ROOT / "Code" / "Part 4" / "Part4_L2_UNet.py"
GAN_PATH = PROJECT_ROOT / "Code" / "Part 4" / "Part4_L3_GAN.py"


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_unet_defaults_to_full_test_set_and_requires_foreground_labels(monkeypatch) -> None:
    """The required discrete DSC threshold applies to foreground classes 1--3 only."""
    unet = load_module("part4_unet", UNET_PATH)
    monkeypatch.setattr(sys, "argv", ["Part4_L2_UNet.py"])

    args = unet.parse_args()

    assert args.test_limit is None
    assert unet.foreground_dsc_target_met(np.array([0.10, 0.91, 0.92, 0.93], dtype=np.float32))
    assert unet.foreground_dsc_target_met(np.array([0.91, 0.91, 0.92, 0.93], dtype=np.float32))
    assert not unet.foreground_dsc_target_met(np.array([0.91, 0.91, 0.90, 0.93], dtype=np.float32))


def test_unet_cross_entropy_accepts_logits_and_keeps_one_hot_dice_targets() -> None:
    """Cross-entropy must use raw logits while the categorical target stays one-hot for Dice."""
    unet = load_module("part4_unet_loss", UNET_PATH)
    logits = torch.tensor([[[[2.0]], [[-1.0]], [[0.5]], [[0.0]]]])
    target_one_hot = torch.nn.functional.one_hot(torch.tensor([[[2]]]), num_classes=4).permute(0, 3, 1, 2).float()

    actual = unet.categorical_cross_entropy(logits, target_one_hot)
    expected = torch.nn.functional.cross_entropy(logits, target_one_hot.argmax(dim=1))

    assert torch.allclose(actual, expected)


def test_gan_defaults_to_full_training_split(monkeypatch) -> None:
    """A normal GAN invocation must not silently truncate OASIS to a 512-image demo."""
    gan = load_module("part4_gan_cli", GAN_PATH)
    monkeypatch.setattr(sys, "argv", ["Part4_L3_GAN.py"])

    assert gan.parse_args().max_samples is None


def test_gan_epoch_checkpoint_preserves_resumable_training_state(tmp_path: Path) -> None:
    """Catch a regression that stores only final weights and cannot resume from a good epoch."""
    gan = load_module("part4_gan", GAN_PATH)
    generator = gan.Generator()
    discriminator = gan.Discriminator()
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4)
    fixed_noise = torch.randn(9, gan.LATENT_DIM)
    history = [(1, 1.25, 0.75)]

    checkpoint_path = gan.save_training_checkpoint(
        checkpoint_dir=tmp_path,
        epoch=1,
        generator=generator,
        discriminator=discriminator,
        opt_g=opt_g,
        opt_d=opt_d,
        fixed_noise=fixed_noise,
        history=history,
    )
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    assert checkpoint_path.name == "checkpoint_epoch_001.pt"
    assert saved["epoch"] == 1
    assert saved["history"] == history
    assert torch.equal(saved["fixed_noise"], fixed_noise)
    assert set(saved) >= {"generator_state_dict", "discriminator_state_dict", "optimizer_g_state_dict", "optimizer_d_state_dict"}

    resumed_epoch, resumed_history, resumed_noise = gan.load_training_checkpoint(
        checkpoint_path, generator, discriminator, opt_g, opt_d, torch.device("cpu")
    )

    assert resumed_epoch == 1
    assert resumed_history == history
    assert torch.equal(resumed_noise, fixed_noise)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA checkpoint map-location coverage")
def test_gan_resume_moves_cpu_rng_state_back_from_cuda(tmp_path: Path) -> None:
    """Catch CUDA map-location turning the CPU RNG state into an invalid CUDA tensor."""
    gan = load_module("part4_gan_cuda_resume", GAN_PATH)
    generator = gan.Generator().cuda()
    discriminator = gan.Discriminator().cuda()
    opt_g = torch.optim.Adam(generator.parameters(), lr=2e-4)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4)
    checkpoint_path = gan.save_training_checkpoint(
        tmp_path, 1, generator, discriminator, opt_g, opt_d, torch.randn(9, gan.LATENT_DIM), [(1, 1.0, 1.0)]
    )

    resumed_epoch, _, _ = gan.load_training_checkpoint(
        checkpoint_path, generator, discriminator, opt_g, opt_d, torch.device("cuda")
    )

    assert resumed_epoch == 1
