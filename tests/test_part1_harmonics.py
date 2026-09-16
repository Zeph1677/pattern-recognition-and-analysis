"""Behavioural tests for the Part 1 Fourier-series demonstration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "Code" / "File" / "Part1.py"
MODULE_SPEC = importlib.util.spec_from_file_location("part1", MODULE_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
part1 = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(part1)


def test_harmonic_comparison_includes_required_20_and_50_terms() -> None:
    """The saved demonstration explicitly compares the requested reconstruction depths."""
    assert part1.HARMONIC_COUNTS == (1, 3, 5, 20, 50)


def test_harmonic_reconstructions_share_the_input_time_grid() -> None:
    """Every comparison curve is generated on the same time grid as the reference square wave."""
    time = np.linspace(0.0, 1.0, 32, endpoint=False)
    reconstructions = part1.build_harmonic_reconstructions(time, fundamental_frequency=1.0)

    assert tuple(reconstructions) == part1.HARMONIC_COUNTS
    assert all(curve.shape == time.shape for curve in reconstructions.values())
