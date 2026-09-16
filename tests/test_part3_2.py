"""Behavioural tests for the Part 3.2 Rangpur training entry point."""

from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path

import torch

MODULE_PATH = Path(__file__).resolve().parents[1] / "Code" / "Part 3" / "Part3_2.py"
MODULE_SPEC = importlib.util.spec_from_file_location("part3_2", MODULE_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
part3_2 = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(part3_2)


def test_run_provenance_identifies_exact_training_source() -> None:
    """Cluster metrics can be tied to the precise local Part 3.2 source file."""
    provenance = part3_2.collect_run_provenance(torch.device("cpu"))

    expected_hash = hashlib.sha256(MODULE_PATH.read_bytes()).hexdigest()
    assert provenance["script_path"] == str(MODULE_PATH.resolve())
    assert provenance["script_sha256"] == expected_hash
    assert provenance["device"] == "cpu"
    assert provenance["gpu_name"] is None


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


def test_training_io_cadence_is_configurable_and_keeps_final_epoch() -> None:
    """Fast runs avoid an unnecessary full checkpoint write after every epoch."""
    args = part3_2.parse_args(["--checkpoint-every", "5", "--metrics-every", "5"])

    assert args.checkpoint_every == 5
    assert args.metrics_every == 5
    assert part3_2.should_persist_epoch(epoch=1, total_epochs=100, every=5) is False
    assert part3_2.should_persist_epoch(epoch=5, total_epochs=100, every=5) is True
    assert part3_2.should_persist_epoch(epoch=100, total_epochs=100, every=5) is True


def test_warmup_epochs_stay_fixed_when_total_training_epochs_change() -> None:
    """The Appendix-B 15-epoch warm-up is not stretched to 43 epochs in a 100-epoch run."""
    args = part3_2.parse_args(["--epochs", "80", "--warmup-epochs", "15", "--checkpoint-every", "20"])

    assert args.warmup_epochs == 15
    assert args.checkpoint_every == 20
    assert part3_2.warmup_steps_for_training(total_steps=3_600, steps_per_epoch=45, warmup_epochs=args.warmup_epochs) == 675


def test_fast_a100_options_keep_artifacts_beneath_requested_output_directory(tmp_path: Path) -> None:
    """A full Rangpur run can opt into throughput settings without writing above its project directory."""
    output_dir = tmp_path / "checkpoints"
    args = part3_2.parse_args(
        ["--output-dir", str(output_dir), "--channels-last", "--compile-model"]
    )

    assert args.channels_last is True
    assert args.compile_model is True
    assert args.save_model == output_dir / "cifar10_resnet18_final.pt"
    assert args.checkpoint == output_dir / "cifar10_resnet18_best.pt"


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


def test_evaluation_loaders_do_not_fork_extra_workers(monkeypatch, tmp_path: Path) -> None:
    """Validation and test must not fork another worker pool beside training."""
    class FakeCIFAR10:
        def __init__(self, _root: str, train: bool, transform, download: bool) -> None:
            self.train = train

        def __len__(self) -> int:
            return 50_000 if self.train else 10_000

    observed_workers: list[int] = []

    class RecordingLoader:
        def __init__(self, _dataset, **kwargs) -> None:
            observed_workers.append(kwargs["num_workers"])

    monkeypatch.setattr(part3_2.datasets, "CIFAR10", FakeCIFAR10)
    monkeypatch.setattr(part3_2, "DataLoader", RecordingLoader)

    part3_2.build_loaders(tmp_path, batch_size=1024, num_workers=8, download=False, validation_size=5_000, seed=42)

    assert observed_workers == [8, 0, 0]


def test_training_state_and_metrics_are_written_for_resumption(tmp_path: Path) -> None:
    """An interrupted cluster run retains both its state and its measured epoch data."""
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    state_path = tmp_path / "last.pt"
    metrics_path = tmp_path / "metrics.jsonl"

    part3_2.save_training_state(
        state_path, model, optimizer, scaler, epoch=3, global_step=123, best_validation_accuracy=0.91,
        args=part3_2.parse_args([]),
    )
    part3_2.append_metrics(metrics_path, {"epoch": 3, "validation_accuracy": 0.91})

    saved = torch.load(state_path, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 3
    assert saved["global_step"] == 123
    assert saved["best_validation_accuracy"] == 0.91
    assert "optimizer_state_dict" in saved
    assert "scaler_state_dict" in saved
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == {"epoch": 3, "validation_accuracy": 0.91}


def test_validation_selection_checkpoint_excludes_resume_only_state(tmp_path: Path) -> None:
    """Best-model selection stores only inference weights and selection metadata."""
    model = torch.nn.Linear(2, 2)
    best_path = tmp_path / "best.pt"

    part3_2.save_model_selection_checkpoint(best_path, model, epoch=10, validation_accuracy=0.94)

    saved = torch.load(best_path, map_location="cpu", weights_only=False)
    assert saved["epoch"] == 10
    assert saved["best_validation_accuracy"] == 0.94
    assert "model_state_dict" in saved
    assert "optimizer_state_dict" not in saved
    assert "scaler_state_dict" not in saved
