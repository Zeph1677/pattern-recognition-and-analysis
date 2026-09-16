"""Regression tests for the Part 3.1 LFW classifier."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch


MODULE_PATH = Path(__file__).resolve().parents[1] / "Code" / "Part 3" / "Part3_1.py"
SPEC = importlib.util.spec_from_file_location("part3_1", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
part3_1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(part3_1)


def test_loss_upweights_underrepresented_lfw_identities() -> None:
    """Inverse-frequency weights prevent the majority-class-only solution."""
    labels = torch.tensor([0, 0, 0, 0, 1], dtype=torch.int64)
    criterion = part3_1.build_criterion(labels, num_classes=2)

    assert isinstance(criterion, torch.nn.CrossEntropyLoss)
    assert criterion.weight is not None
    assert criterion.weight[1] > criterion.weight[0]


def test_cnn_normalizes_each_convolutional_block() -> None:
    """Both required 3x3 convolutional blocks must stabilize their activations."""
    model = part3_1.LFWCNN(input_shape=(50, 37), num_classes=7)

    assert sum(isinstance(layer, torch.nn.BatchNorm2d) for layer in model.features) == 2


def test_training_cli_keeps_part_3_1_evidence_beneath_output_directory(tmp_path: Path) -> None:
    """A formal LFW run has durable metrics, checkpoint, and classification-report paths."""
    output_dir = tmp_path / "part3_1_results"
    args = part3_1.parse_args(["--output-dir", str(output_dir)])

    assert args.output_dir == output_dir
    assert args.save_best_model == output_dir / "lfw_cnn_best.pt"
    assert args.metrics_file == output_dir / "lfw_cnn_metrics.jsonl"
    assert args.report_file == output_dir / "lfw_cnn_classification_report.txt"


def test_lfw_metrics_are_appended_as_jsonl(tmp_path: Path) -> None:
    """Per-epoch evidence remains machine-readable without overwriting prior records."""
    metrics_file = tmp_path / "metrics" / "lfw.jsonl"

    part3_1.append_metrics(metrics_file, {"epoch": 1, "validation_accuracy": 0.7})
    part3_1.append_metrics(metrics_file, {"event": "final_test", "test_accuracy": 0.8})

    records = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines()]
    assert records == [
        {"epoch": 1, "validation_accuracy": 0.7},
        {"event": "final_test", "test_accuracy": 0.8},
    ]
