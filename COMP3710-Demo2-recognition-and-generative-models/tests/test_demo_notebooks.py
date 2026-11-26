"""Structural checks for the Part 1 and Part 2 live-demonstration notebooks."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def notebook_source(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(cell["source"]) for cell in notebook["cells"])


def test_part1_notebook_uses_current_script_and_required_harmonics() -> None:
    """The notebook embeds the required Fourier implementations and answers the timing prompt."""
    source = notebook_source(ROOT / "Code" / "Part1.ipynb")

    assert "HARMONIC_COUNTS = (1, 3, 5, 20, 50)" in source
    assert "def naive_dft(signal: np.ndarray)" in source
    assert "def naive_dft(x: torch.Tensor)" in source
    assert "def run_benchmark()" in source
    assert "At N=1024, Torch FFT was fastest" in source


def test_part2_notebook_uses_current_eigenfaces_script() -> None:
    """The notebook embeds the maintained PCA/RF pipeline and matches its saved result."""
    source = notebook_source(ROOT / "Code" / "Part2.ipynb")

    assert "n_components = 150" in source
    assert "Random Forest" in source
    assert "RandomForestClassifier" in source
    assert "np.linalg.svd(X_train_centered" in source
    assert "65.53% held-out test accuracy" in source
