"""Structural checks for the Part 1 and Part 2 live-demonstration notebooks."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def notebook_source(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(cell["source"]) for cell in notebook["cells"])


def test_part1_notebook_uses_current_script_and_required_harmonics() -> None:
    """The live notebook demonstrates the maintained Part 1 source and 20/50-term comparison."""
    source = notebook_source(ROOT / "Code" / "Part1.ipynb")

    assert 'runpy.run_path("File/Part1.py", run_name="__main__")' in source
    assert "1 / 3 / 5 / 20 / 50" in source


def test_part2_notebook_uses_current_eigenfaces_script() -> None:
    """The live notebook delegates PCA, compactness, and Random Forest work to the maintained source."""
    source = notebook_source(ROOT / "Code" / "Part2.ipynb")

    assert 'runpy.run_path("File/Part2.py", run_name="__main__")' in source
    assert "150 eigenfaces" in source
    assert "Random Forest" in source
