# Part 1 of 4 - Discrete Fourier Transform (PyTorch: GPU with CPU fallback)
#
# This file re-implements the three Part 1 functions using PyTorch tensor
# operations and benchmarks them.
#
#   square_wave            -> periodic square wave, sampled at t
#   square_wave_fourier    -> odd-harmonic Fourier series approximation
#   naive_dft              -> O(N^2) DFT using explicit tensor maths (NOT torch.fft)
#
# The same code uses the GPU when one is available and falls back to the CPU
# otherwise. Two methods are compared for timing:
#   1. naive_dft       (our hand-written O(N^2) DFT)
#   2. torch.fft.fft   (PyTorch's optimised O(N log N) FFT)

from __future__ import annotations

import time

import torch

# ---------------------------------------------------------------------------
# Device selection: use the GPU if available, otherwise the CPU.
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Signal parameters (kept consistent with the NumPy Part1.py).
N = 2048
T = 1.0
F0 = 1.0
DFT_HARMONICS = 50


def describe_device() -> None:
    """Print which device is being used so the demo output is unambiguous."""
    if DEVICE.type == "cuda":
        print(f"[device] Using GPU: {torch.cuda.get_device_name(DEVICE)}")
    else:
        print("[device] No CUDA GPU detected - falling back to CPU.")


# ---------------------------------------------------------------------------
# 1) square_wave using torch operations
# ---------------------------------------------------------------------------
def square_wave(t: torch.Tensor, frequency: float = F0) -> torch.Tensor:
    """Return a periodic square wave (values in {-1, +1}) sampled at t."""
    return torch.where(
        torch.sin(2.0 * torch.pi * frequency * t) >= 0.0,
        torch.ones_like(t),
        -torch.ones_like(t),
    )


# ---------------------------------------------------------------------------
# 2) square_wave_fourier using torch operations
# ---------------------------------------------------------------------------
def square_wave_fourier(
    t: torch.Tensor, frequency: float, n_terms: int
) -> torch.Tensor:
    """Approximate a square wave with the first n_terms odd harmonics."""
    result = torch.zeros_like(t)
    for k in range(n_terms):
        harmonic = 2 * k + 1
        result = result + torch.sin(2.0 * torch.pi * harmonic * frequency * t) / harmonic
    return (4.0 / torch.pi) * result


# ---------------------------------------------------------------------------
# 3) naive_dft using explicit tensor maths (NO torch.fft)
# ---------------------------------------------------------------------------
def naive_dft(x: torch.Tensor) -> torch.Tensor:
    """O(N^2) DFT of a 1D tensor, computed with explicit tensor operations.

    The DFT matrix W has entries W[k, n] = exp(-2j*pi*k*n/N). The transform is
    the matrix-vector product W @ x. This runs on whatever device x lives on
    (GPU if available). It does NOT use the built-in FFT, so it keeps the O(N^2)
    work of the naive algorithm, merely vectorised onto the accelerator.
    """
    n = x.shape[0]
    # float64 keeps the accumulated error small enough to match torch.fft.
    idx = torch.arange(n, device=x.device, dtype=torch.float64)
    # angle[k, n] = -2*pi*k*n / N
    angle = -2.0 * torch.pi * torch.outer(idx, idx) / n
    w = torch.complex(torch.cos(angle), torch.sin(angle))
    return w @ x.to(torch.complex128)


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------
def _synchronize() -> None:
    """GPU kernels are asynchronous; sync so the timer measures real work."""
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def benchmark(fn, *args, repeats: int = 10, warmup: int = 3) -> float:
    """Return the best (minimum) wall-clock time over several runs.

    Warm-up matters on the GPU: the first call pays for CUDA context setup and
    kernel autotuning and would otherwise dominate the measurement.
    """
    for _ in range(warmup):
        fn(*args)
    _synchronize()

    best = float("inf")
    for _ in range(repeats):
        _synchronize()
        start = time.perf_counter()
        fn(*args)
        _synchronize()
        best = min(best, time.perf_counter() - start)
    return best


# ---------------------------------------------------------------------------
# NumPy reference methods (for CPU comparison)
# ---------------------------------------------------------------------------
def numpy_naive_dft(x):
    """O(N^2) DFT using pure Python loops - the slowest method."""
    import numpy as np

    n = len(x)
    spectrum = np.zeros(n, dtype=np.complex128)
    for k in range(n):
        total = 0.0j
        for m in range(n):
            total += x[m] * np.exp(-2j * np.pi * k * m / n)
        spectrum[k] = total
    return spectrum


# ---------------------------------------------------------------------------
# Benchmark driver
# ---------------------------------------------------------------------------
def run_benchmark() -> None:
    import numpy as np

    describe_device()

    # Large sizes are used so the O(N^2) vs O(N log N) difference is visible;
    # small N is dominated by fixed kernel-launch overhead on the GPU.
    sizes = [256, 512, 1024, 2048, 4096]
    header = (
        f"\n{'N':>6} | {'numpy naive':>12} | {'torch naive (dev)':>17} | "
        f"{'torch.fft (dev)':>15}"
    )
    print(header)
    print("-" * len(header))

    for n in sizes:
        # NumPy CPU signal.
        t_np = np.linspace(0.0, T, n, endpoint=False)
        sig_np = (4 / np.pi) * sum(
            np.sin(2 * np.pi * (2 * k + 1) * F0 * t_np) / (2 * k + 1)
            for k in range(DFT_HARMONICS)
        )

        # torch signal on the selected device (GPU if available).
        t_dev = torch.linspace(0.0, T, n + 1, device=DEVICE)[:n]
        sig_dev = square_wave_fourier(t_dev, F0, DFT_HARMONICS)

        # naive_dft in pure Python is slow; cap its N to keep the demo quick.
        if n <= 1024:
            t_numpy_naive = benchmark(numpy_naive_dft, sig_np, repeats=2, warmup=1)
        else:
            t_numpy_naive = float("nan")

        t_naive_dev = benchmark(naive_dft, sig_dev, repeats=5, warmup=2)
        t_fft_dev = benchmark(torch.fft.fft, sig_dev, repeats=20, warmup=3)

        numpy_str = "skipped" if np.isnan(t_numpy_naive) else f"{t_numpy_naive:.6f}s"
        print(
            f"{n:>6} | {numpy_str:>12} | {t_naive_dev:>16.6f}s | "
            f"{t_fft_dev:>14.6f}s"
        )

    # Correctness check: our naive DFT must match the library FFT.
    t_dev = torch.linspace(0.0, T, N + 1, device=DEVICE)[:N]
    signal = square_wave_fourier(t_dev, F0, DFT_HARMONICS)
    a = naive_dft(signal).to(torch.complex128)
    b = torch.fft.fft(signal).to(torch.complex128)
    # torch.fft uses single precision internally, so the absolute error scales
    # with the signal magnitude (~1e3 here). A relative-error test is the right
    # way to confirm the naive DFT and the library FFT agree.
    rel_err = (a - b).abs().max() / b.abs().max()
    matches = bool(rel_err < 1e-5)
    print(f"\nnaive_dft matches torch.fft.fft: {matches} (max relative error {rel_err:.2e})")


def main() -> None:
    run_benchmark()
    if DEVICE.type != "cuda":
        print(
            "\nNote: results above are on CPU. Run on a machine with a CUDA GPU "
            "to see the accelerated timings (the same code will use it "
            "automatically)."
        )


if __name__ == "__main__":
    main()
