"""Behavioural tests for the Part 3.2 Rangpur training entry point."""

from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "Code" / "Part 3" / "Part3_2.py"
MODULE_SPEC = importlib.util.spec_from_file_location("part3_2", MODULE_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
part3_2 = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(part3_2)


def test_training_cli_exposes_validation_checkpoint_and_metrics_controls(tmp_path: Path) -> None:
    """A cluster run can select a validation cadence and durable output paths."""
    args = part3_2.parse_args(
        [
            "--validation-size", "5000",
            "--validate-every", "5",
            "--save-best-model", str(tmp_path / "best.pt"),
            "--save-last-model", str(tmp_path / "last.pt"),
            "--metrics-file", str(tmp_path / "metrics.jsonl"),
            "--resume", str(tmp_path / "last.pt"),
        ]
    )

    assert args.validation_size == 5000
    assert args.validate_every == 5
    assert args.save_best_model == tmp_path / "best.pt"
    assert args.save_last_model == tmp_path / "last.pt"
    assert args.metrics_file == tmp_path / "metrics.jsonl"
    assert args.resume == tmp_path / "last.pt"


def test_validation_indices_are_reproducible_disjoint_and_complete() -> None:
    """The held-out validation split is deterministic and never touches test data."""
    train_indices, validation_indices = part3_2.make_train_validation_indices(50_000, 5_000, seed=42)
    repeated_train, repeated_validation = part3_2.make_train_validation_indices(50_000, 5_000, seed=42)

    assert len(train_indices) == 45_000
    assert len(validation_indices) == 5_000
    assert train_indices == repeated_train
    assert validation_indices == repeated_validation
    assert not set(train_indices).intersection(validation_indices)
    assert set(train_indices).union(validation_indices) == set(range(50_000))
