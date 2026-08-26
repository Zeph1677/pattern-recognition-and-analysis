import numpy as np
import matplotlib.pyplot as plt
import time

# Part 1 of 4 - Discrete Fourier Transform

# Set parameters for the signal
N = 2048    # Number of sample points
T = 1.0     # Duration of the signal in seconds
f0 = 1      # Fundamental frequency of the square wave in Hz

# List of harmonic numbers used to construct the square wave
harmonics = [1 , 3 , 5]

# Define the square wave function
def square_wave (t) :
    return np . sign ( np . sin (2.0 * np . pi * f0 * t ) )

# Fourier series approximation of the square wave
def square_wave_fourier ( t, f0, N):
    result = np . zeros_like (t)
    for k in range (N) :
        # The Fourier series of a square wave contains only odd harmonics .
        n = 2 * k + 1
        # Add harmonics to reconstruct the square wave .
        result += np . sin (2 * np . pi * n * f0 * t ) / n
    return (4 / np . pi ) * result

# Create the time vector
# np . linspace generates evenly spaced numbers over a specified interval .
# We use endpoint = False because the interval is periodic .
t = np . linspace (0.0 , T , N , endpoint = False )

# Generate the original square wave
square = square_wave ( t )

plt . figure ( figsize =(12 , 8) )
# Plot the original square wave
plt . subplot (2 , 3 , 1)
plt . plot (t , square , 'k ' , label = " Square wave " )
plt . title ( " Original Square Wave " )
plt . ylim ( -1.5 , 1.5)
plt . grid ( True )
plt . legend ()

# Plot Fourier reconstructions under different number of harmonics
for i , Nh in enumerate ( harmonics , start =2) :
    plt . subplot (2 , 3 , i)
    y = square_wave_fourier( t , f0, Nh)
    plt.plot(t , y , label = f" N ={Nh} harmonics " )
    plt.plot(t , square , 'k--', alpha =0.5 , label = " Square wave " )
    plt.title(f"Fourier Approximation with N ={Nh}")
    plt.ylim( -1.5 , 1.5)
    plt.grid( True )
    plt.legend ()

plt.tight_layout ()
plt.show ()

# 2. Apply the DFT and time the execution
def naive_dft(x):
    """
    Compute the Discrete Fourier Transform ( DFT ) of a 1 D signal .
    This is a " naive " implementation that directly follows the DFT formula ,
    which has a time complexity of O ( N ^2) .
    Args :
        x ( np . ndarray ) : The input signal , a 1 D NumPy array .
    Returns :
        np . ndarray : The complex - valued DFT of the input signal .
    """

    N = len(x)
    X = np.zeros(N, dtype=np.complex128)
    for k in range(N):
        for n in range(N):
            angle = -2j * np.pi * k * n / N
            X[k] += x[n] * np.exp(angle)
    return X

signal = square_wave_fourier(t, f0, 50)

start_time_naive = time.time()
dft_result = naive_dft(signal)
end_time_naive = time.time()
naive_duration = end_time_naive - start_time_naive

start_time_fft = time.time()
fft_result = np.fft.fft(signal)
end_time_fft = time.time()
fft_duration = end_time_fft - start_time_fft


# 3. Print Timings and Verification
print ( " --- DFT / FFT Performance Comparison ---" )
print (f" Naive DFT Execution Time : { naive_duration :.6 f } seconds " )
print (f" NumPy FFT Execution Time : { fft_duration :.6 f } seconds " )

if fft_duration > 0:
    print(f" FFT is approximately { naive_duration / fft_duration :.2 f } times faster.")
else :
    print("FFT was too fast to measure a significant duration difference.")

print(f"\nOur DFT implementation is close to NumPy 's FFT : { np . allclose ( dft_result ,fft_result )}")
