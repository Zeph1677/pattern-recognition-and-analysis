"""Structural acceptance tests for the Part 1 demonstration notebook."""

from __future__ import annotations

import json
from pathlib import Path


NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "Code" / "Part1.ipynb"


def notebook_code() -> str:
    """Return all executable notebook cells as one source string."""
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )


def test_notebook_uses_50_term_signal_for_dft_and_shows_saved_demo_figures() -> None:
    """The Part 1 demo must analyse the required 50-term reconstruction."""
    source = notebook_code()

    assert "signal = reconstructions[50]" in source
    assert '"square_wave_harmonic_comparison.png"' in source
    assert '"square_wave_dft_spectrum.png"' in source
    assert 'REPOSITORY_ROOT / "checkpoints" / "part1"' in source


def test_notebook_keeps_the_pytorch_dft_explicit_and_double_precision() -> None:
    """The assessed Torch DFT must be tensor arithmetic, not an FFT wrapper."""
    source = notebook_code()

    assert "torch.outer(index, index)" in source
    assert "torch.complex128" in source
