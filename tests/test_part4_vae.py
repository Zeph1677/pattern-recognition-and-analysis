"""Regression coverage for the Part 4 VAE cluster entry point."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


VAE_PATH = Path(__file__).resolve().parents[1] / "Code" / "Part 4" / "Part4_L1_VAE.py"


def load_vae_module():
    spec = importlib.util.spec_from_file_location("part4_vae", VAE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_vae_accepts_slurm_worker_and_amp_options(monkeypatch, tmp_path: Path) -> None:
    """The VAE CLI must accept the options passed by run_part4.slurm."""
    vae = load_vae_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "Part4_L1_VAE.py",
            "--num-workers",
            "4",
            "--mixed-precision",
            "--output-dir",
            str(tmp_path),
        ],
    )

    args = vae.parse_args()

    assert args.num_workers == 4
    assert args.mixed_precision is True


def test_vae_defaults_to_full_training_split(monkeypatch) -> None:
    """A normal VAE invocation must not silently truncate OASIS to a 512-image demo."""
    vae = load_vae_module()
    monkeypatch.setattr(sys, "argv", ["Part4_L1_VAE.py"])

    assert vae.parse_args().max_samples is None
