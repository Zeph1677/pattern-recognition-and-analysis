"""Part 1: Fourier-series square-wave reconstruction and DFT/FFT comparison."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SAMPLE_COUNT = 2048
DURATION_SECONDS = 1.0
FUNDAMENTAL_FREQUENCY = 1.0
HARMONIC_COUNTS = (1, 3, 5, 20, 50)


def square_wave(time_values: np.ndarray, fundamental_frequency: float = FUNDAMENTAL_FREQUENCY) -> np.ndarray:
    """Return the ideal unit-amplitude square wave used as the reconstruction reference."""
    return np.sign(np.sin(2.0 * np.pi * fundamental_frequency * time_values))


def square_wave_fourier(time_values: np.ndarray, fundamental_frequency: float, harmonic_count: int) -> np.ndarray:
    """Approximate a square wave with the first ``harmonic_count`` odd Fourier terms."""
    result = np.zeros_like(time_values, dtype=float)
    for term_index in range(harmonic_count):
        harmonic = 2 * term_index + 1
        result += np.sin(2.0 * np.pi * harmonic * fundamental_frequency * time_values) / harmonic
    return (4.0 / np.pi) * result


def build_harmonic_reconstructions(
    time_values: np.ndarray, fundamental_frequency: float = FUNDAMENTAL_FREQUENCY,
) -> dict[int, np.ndarray]:
    """Build all required 1/3/5/20/50-term curves on one shared time grid."""
    return {count: square_wave_fourier(time_values, fundamental_frequency, count) for count in HARMONIC_COUNTS}


def plot_harmonic_comparison(
    time_values: np.ndarray, reference: np.ndarray, reconstructions: dict[int, np.ndarray], output_path: Path,
) -> None:
    """Save the required reconstruction comparison with 20- and 50-term panels."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    axes = axes.ravel()
    axes[0].plot(time_values, reference, "k", label="Ideal square wave")
    axes[0].set_title("Ideal square wave")
    for axis, count in zip(axes[1:], HARMONIC_COUNTS):
        axis.plot(time_values, reconstructions[count], label=f"{count} odd-harmonic terms")
        axis.plot(time_values, reference, "k--", alpha=0.45, label="Ideal square wave")
        axis.set_title(f"Fourier reconstruction: {count} terms")
    for axis in axes:
        axis.set_ylim(-1.5, 1.5)
        axis.grid(True)
        axis.legend(fontsize=8)
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("Amplitude")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def naive_dft(signal: np.ndarray) -> np.ndarray:
    """Compute the O(N²) DFT directly from its definition."""
    sample_count = len(signal)
    spectrum = np.zeros(sample_count, dtype=np.complex128)
    for frequency_index in range(sample_count):
        for sample_index in range(sample_count):
            angle = -2j * np.pi * frequency_index * sample_index / sample_count
            spectrum[frequency_index] += signal[sample_index] * np.exp(angle)
    return spectrum


def plot_spectrum(time_values: np.ndarray, signal: np.ndarray, fft_result: np.ndarray, output_path: Path) -> None:
    """Save the time-domain input and DFT magnitude spectrum used in the timing comparison."""
    sample_count = len(time_values)
    frequencies = np.fft.fftfreq(sample_count, d=DURATION_SECONDS / sample_count)[: sample_count // 2]
    magnitude = 2.0 / sample_count * np.abs(fft_result[: sample_count // 2])
    figure, (time_axis, frequency_axis) = plt.subplots(2, 1, figsize=(12, 10))
    time_axis.plot(time_values, signal, color="cyan")
    time_axis.set(title="50-term square-wave input", xlabel="Time (s)", ylabel="Amplitude", xlim=(0, 1.0))
    time_axis.grid(True)
    frequency_axis.stem(frequencies, magnitude, basefmt=" ")
    frequency_axis.set(title="DFT magnitude spectrum", xlabel="Frequency (Hz)", ylabel="Magnitude", xlim=(0, 50))
    frequency_axis.grid(True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COMP3710 Part 1 Fourier reconstruction and DFT/FFT comparison")
    parser.add_argument(
        "--output-dir", type=Path, default=Path.cwd() / "checkpoints" / "part1",
        help="Directory for the harmonic comparison and DFT spectrum figures.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    time_values = np.linspace(0.0, DURATION_SECONDS, SAMPLE_COUNT, endpoint=False)
    reference = square_wave(time_values)
    reconstructions = build_harmonic_reconstructions(time_values)
    comparison_path = args.output_dir / "square_wave_harmonic_comparison.png"
    plot_harmonic_comparison(time_values, reference, reconstructions, comparison_path)
    print(f"Saved 1/3/5/20/50 harmonic comparison: {comparison_path}")
    print("More terms sharpen the edges; Gibbs overshoot remains but is confined nearer each jump.")

    signal = reconstructions[50]
    start = time.perf_counter()
    dft_result = naive_dft(signal)
    naive_seconds = time.perf_counter() - start
    start = time.perf_counter()
    fft_result = np.fft.fft(signal)
    fft_seconds = time.perf_counter() - start
    print("--- DFT / FFT Performance Comparison ---")
    print(f"Naive DFT Execution Time: {naive_seconds:.6f} s")
    print(f"NumPy FFT Execution Time: {fft_seconds:.6f} s")
    if fft_seconds > 0:
        print(f"FFT is approximately {naive_seconds / fft_seconds:.2f} times faster.")
    print(f"Our DFT implementation is close to NumPy's FFT: {np.allclose(dft_result, fft_result)}")
    spectrum_path = args.output_dir / "square_wave_dft_spectrum.png"
    plot_spectrum(time_values, signal, fft_result, spectrum_path)
    print(f"Saved DFT spectrum: {spectrum_path}")


if __name__ == "__main__":
    main()
