# Part 1 Report - Discrete Fourier Transform

## Objective
This part demonstrates how a square wave can be represented in both the time domain and the frequency domain. It also compares a naive implementation of the Discrete Fourier Transform (DFT) with NumPy's Fast Fourier Transform (FFT).

## Method
The script in [Code/Part1.py](Code/Part1.py) defines a square wave with a fundamental frequency of 1 Hz and samples it over 2048 points. The square wave is first reconstructed from its Fourier series using only odd harmonics. Three low-order approximations are shown with 1, 3, and 5 harmonics, which makes the effect of increasing harmonic count easy to observe.

The Fourier series approximation is implemented as a truncated sum of odd sine terms:

$$
f(t) \approx \frac{4}{\pi}\sum_{k=0}^{N-1} \frac{\sin\left(2\pi(2k+1)f_0 t\right)}{2k+1}
$$

The script then constructs a signal using 50 harmonics and computes its spectrum using two methods:

1. A naive double-loop DFT with $O(N^2)$ complexity.
2. NumPy's FFT with $O(N \log N)$ complexity.

## Observations
As more harmonics are added, the reconstructed square wave becomes sharper and closer to the ideal shape. The main improvement is around the rising and falling edges. At the same time, a small overshoot near discontinuities remains, which is the expected Gibbs phenomenon.

The frequency-domain plot shows strong peaks at odd harmonic frequencies, which matches the structure of the square-wave Fourier series. The even harmonics remain absent or very small because the waveform is odd-symmetric.

The naive DFT and FFT should produce nearly identical spectra for the same input signal. Any tiny differences come from floating-point rounding and the fact that the FFT is a numerically optimized algorithm.

## Performance Discussion
The naive DFT is much slower because it evaluates every output frequency against every input sample. That makes the cost grow quadratically with the number of samples. The FFT reorganizes the same computation using divide-and-conquer structure, reducing the complexity to roughly $O(N \log N)$.

For small inputs the difference may be modest, but for a signal with 2048 samples the FFT should be dramatically faster. The exact timing depends on the local machine and Python runtime.

## Conclusion
This part shows two key ideas:

- A square wave can be approximated increasingly well by adding odd Fourier harmonics.
- FFT is the practical method for spectral analysis because it returns the same result as DFT with far better performance.

The code in [Code/Part1.py](Code/Part1.py) is a valid demonstration of both the Fourier reconstruction process and the DFT-vs-FFT comparison.