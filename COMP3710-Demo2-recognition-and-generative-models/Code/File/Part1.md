# Part 1 Report - Discrete Fourier Transform

## Objective

This part studies how a square wave can be reconstructed from its Fourier series and then
decomposed back into its frequency components using the Discrete Fourier Transform (DFT).
It also compares a naive DFT implementation against the fast Fourier transform (FFT), in
NumPy and in PyTorch on both CPU and GPU, to explain the observed timing differences.

The NumPy reference implementation is in [Part1.py](Part1.py) and the PyTorch
implementation (with automatic GPU selection and CPU fallback) is in
[Part1_torch.py](Part1_torch.py).

---

## Section 1

### Question 1: Effect of increasing the number of harmonics (20 or 50)

A square wave contains only odd harmonics of the fundamental frequency. The Fourier series
approximation is

```
f(t) = (4 / pi) * sum_{k=0}^{N-1} sin(2 * pi * (2k+1) * f0 * t) / (2k+1)
```

so each additional term is an odd harmonic with amplitude proportional to `1 / n`.

The maintained script saves a single `1 / 3 / 5 / 20 / 50` comparison figure as
`checkpoints/part1/square_wave_harmonic_comparison.png` by default. Increasing the number of harmonics from `[1, 3, 5]` to 20 or 50 changes the reconstruction in
three clear ways:

1. **Sharpness.** With more harmonics the rising and falling edges become much steeper, so the
   approximation climbs from a rounded wave (1 to 5 harmonics) towards a near-vertical edge
   (50 harmonics).
2. **Accuracy.** The mean-squared error between the reconstruction and the ideal square wave
   decreases as more odd harmonics are added, because higher-frequency components carry the
   sharp edge information.
3. **The Gibbs phenomenon.** The overshoot near each edge does **not** disappear as the number
   of harmonics grows. The peak overshoot stays at roughly 9% of the jump and only its width
   shrinks. This is the Gibbs phenomenon: truncating an infinite series that has a
   discontinuity always leaves ringing at the discontinuity.

So adding harmonics improves the accuracy and sharpness of the flat regions and edges, but it
cannot remove the ringing, because a truncated Fourier series of a discontinuous function
converges to the function only in the mean-square sense, not uniformly.

---

### Question 2: Comparing the DFT components with the harmonics used to build the wave

After building the square wave (using 50 harmonics) we apply the DFT and inspect the magnitude
spectrum. The dominant peaks appear exactly at **odd multiples of the fundamental**: 1, 3, 5,
7, ... Hz, with magnitudes close to the expected `(4 / pi) / n`. This confirms the DFT recovers
the same harmonic content that was used to construct the signal.

There are, however, small differences from the "ideal" construction:

1. **Missing high harmonics.** The series was truncated at 50 terms, so harmonic content above
   the 99th odd harmonic is absent. The spectrum is therefore not truly infinite.
2. **Spectral leakage.** Because the signal is sampled on a finite grid and is not perfectly
   periodic w.r.t. the bin spacing, energy leaks into neighbouring frequency bins, so the
   spectrum is not perfectly clean, i.e. small non-zero values appear next to the true peaks.
3. **Amplitude and normalisation.** The displayed magnitudes depend on the `2 / N` normalisation
   and on the truncation, so the recovered amplitudes only approximately match `(4 / pi) / n`.
4. **Gibbs ringing in the frequency domain.** The sharp truncation of the series manifests as
   ripples in the reconstructed waveform, which corresponds to the leakage in the spectrum.

Note also that the NumPy reference computes the spectrum with `np.fft.fft`, whereas the lab
code uses the naive `dft_result`. Both give the same result (verified with `np.allclose`), but
only the naive DFT directly demonstrates that the direct definition of the DFT is correct.

---

## Section 2

### Re-implementation using PyTorch (CPU and GPU)

The three functions are re-implemented with PyTorch tensor operations in
[Code/Part1_torch.py](Code/Part1_torch.py):

- `square_wave(t)` returns `+1 / -1` using `torch.where` and `torch.sin`.
- `square_wave_fourier(t, f0, n_terms)` builds the odd-harmonic sum with tensor operations.
- `naive_dft(x)` computes the O(N^2) DFT explicitly by constructing the DFT matrix
  `W[k, n] = exp(-2j*pi*k*n/N)` with `torch.outer`, then applying `W @ x`.

The device is selected automatically:

```python
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

so the same code uses the GPU when one is present and falls back to the CPU otherwise. All
tensors, including the time vector used to build the signal, are created on `DEVICE`.

The `naive_dft` deliberately does **not** call `torch.fft.fft`; it only uses explicit tensor
arithmetic, so it remains the true O(N^2) algorithm, merely vectorised onto the accelerator.

### Timing methodology

GPU kernels are asynchronous, so the correctness of the timings relies on:

- calling `torch.cuda.synchronize()` before and after each timed region, otherwise only the
  kernel launch time (which is almost zero) is measured;
- a warm-up phase, because the first GPU call pays for CUDA context creation and kernel
  autotuning;
- reporting the **minimum** over several repeats, which best reflects the real compute cost.

---

### Observations and the order of the methods

Three methods are compared: the naive DFT (NumPy, and PyTorch on CPU/GPU), and the library FFT
(`np.fft.fft`, `torch.fft.fft`). Typical ordering, fastest to slowest:

1. **Library FFT (GPU)** - fastest.
2. **Library FFT (CPU)**.
3. **Naive DFT (GPU)** - faster than naive on CPU only for large N.
4. **Naive DFT (CPU / Python loops)** - slowest.

### Why is the fastest method the fastest?

The library FFT uses the Cooley-Tukey divide-and-conquer algorithm, reducing the cost from
O(N^2) to O(N log N). It is also implemented in optimised native code (BLAS/cuFFT) that is
cache-friendly and heavily vectorised.

The naive DFT is O(N^2): even when every operation is perfectly parallel on the GPU, the
*number* of operations grows quadratically, so it cannot compete with an O(N log N) method once
N is large. The GPU changes the constant factor, not the complexity.

### Measured timings

The script was run on an NVIDIA GeForce RTX 3060 Laptop GPU (the code falls back to
CPU automatically when no GPU is present). Results, fastest to slowest:

```
     N |  numpy naive | torch naive (GPU) | torch.fft (GPU)
   256 |    0.030214s |         0.000306s |       0.000032s
   512 |    0.122135s |         0.000262s |       0.000027s
  1024 |    0.492073s |         0.000883s |       0.000022s
  2048 |      skipped |         0.003289s |       0.000056s
  4096 |      skipped |         0.012615s |       0.000032s

naive_dft matches torch.fft.fft: True (max relative error 9.58e-08)
```

Ordering of the three methods (fastest to slowest):

1. `torch.fft.fft` on the GPU - fastest, essentially flat (~3e-5 s) across all N.
2. `naive_dft` on the GPU - orders of magnitude faster than the pure-Python version,
   but still grows with N.
3. `naive_dft` in NumPy / pure Python on the CPU - slowest.

`naive_dft` uses `float64` and reproduces `torch.fft.fft` to a maximum relative error of
about `1e-7`, which confirms the implementation is correct (the library FFT computes in
single precision internally, so the absolute error scales with the signal magnitude of
roughly 1300).

### Effect of changing the data size

Benchmarking over `N = 256 ... 4096` shows:

- The **naive DFT time grows roughly four times** each time N doubles, confirming the O(N^2)
  scaling.
- The **FFT grows much more slowly** (roughly proportional to N log N), so the speed-up of the
  FFT over the naive DFT increases with N.
- For **small N**, the GPU version of `naive_dft` may be *slower* than the CPU library FFT,
  because kernel launch overhead and memory-transfer costs dominate and the GPU cannot hide
  them. Only for larger N does the GPU's parallelism outweigh the O(N^2) work.

This explains why "using the GPU" does not automatically mean "faster": it depends on the size
of the work relative to the fixed overheads, and on the algorithmic complexity of the method.

---

## Conclusion

This part shows the relationship between the time and frequency representations of a square
wave. More harmonics give a sharper and more accurate approximation but cannot remove the
Gibbs ringing. The DFT recovers the same odd harmonics used to build the signal, with small
differences explained by truncation, leakage, and normalisation. Re-implementing the functions
in PyTorch (`Part1_torch.py`, automatic GPU/CPU) and benchmarking them shows that the library
FFT is fastest because it has a lower algorithmic complexity (O(N log N) vs O(N^2)), while the
GPU only reduces the constant factor and therefore only helps the naive method for sufficiently
large inputs.

## Reproducible figure command

Run the following command from the repository root before the demonstration:

```bash
python "Code/File/Part1.py" --output-dir "checkpoints/part1"
```

It saves `square_wave_harmonic_comparison.png` and `square_wave_dft_spectrum.png`. The first
figure is the direct visual evidence for the required 20- and 50-term reconstruction comparison.
