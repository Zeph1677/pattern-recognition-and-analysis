"""
COMP3710 Lab Demonstration 1 - Part 1
Gaussian Function and Gabor Filter
By implementing Gaussian and Sine functions using PyTorch tensors
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os

# Create Plot directory if it doesn't exist
plot_dir = os.path.join(os.path.dirname(__file__), '..', 'Plot')
os.makedirs(plot_dir, exist_ok=True)

# ============ Part 1.1: Basic Setup ============
print("=" * 50)
print("Part 1: Gaussian Function and Gabor Filter")
print("=" * 50)

# Import libraries (already done above)
print("\n1. Importing PyTorch and NumPy...")

# Check PyTorch version
print(f"PyTorch Version: {torch.__version__}")

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============ Part 1.1.1: Gaussian Function ============
print("\n2. Computing 2D Gaussian Function...")

# Grid for computing image, subdivide the space
X, Y = np.mgrid[-4.0:4:0.01, -4.0:4:0.01]

# Load into PyTorch tensors
x = torch.Tensor(X)
y = torch.Tensor(Y)

# Transfer to GPU device
x = x.to(device)
y = y.to(device)

# Compute Gaussian function: exp(-r^2/2) where r^2 = x^2 + y^2
gaussian = torch.exp(-(x**2 + y**2) / 2.0)

# Plot Gaussian
print("Plotting Gaussian function...")
plt.figure(figsize=(8, 6))
plt.imshow(gaussian.cpu().numpy(), cmap='viridis')
plt.title('2D Gaussian Function')
plt.colorbar(label='Intensity')
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, 'gaussian.png'), dpi=100, bbox_inches='tight')
plt.show()

# ============ Part 1.1.2: 2D Sine Function ============
print("\n3. Computing 2D Sine Function...")

# Create a sine function with angle dependent on x and y coordinates
# Using a radial frequency to create the characteristic sine wave stripes
frequency = 5.0  # Frequency parameter to control stripe density
sine_function = torch.sin(frequency * (x + y))

# Plot Sine function
plt.figure(figsize=(8, 6))
plt.imshow(sine_function.cpu().numpy(), cmap='RdBu_r')
plt.title('2D Sine Function (x, y dependent)')
plt.colorbar(label='Amplitude')
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, 'sine_function.png'), dpi=100, bbox_inches='tight')
plt.show()

# ============ Part 1.1.3: Gabor Filter (Modulation) ============
print("\n4. Computing Gabor Filter (Gaussian * Sine)...")

# Gabor filter is the product of Gaussian and sine function
gabor_filter = gaussian * sine_function

# Plot Gabor filter
plt.figure(figsize=(8, 6))
plt.imshow(gabor_filter.cpu().numpy(), cmap='RdBu_r')
plt.title('Gabor Filter (Gaussian × Sine) - Biological receptive field approximation')
plt.colorbar(label='Intensity')
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, 'gabor_filter.png'), dpi=100, bbox_inches='tight')
plt.show()

# ============ Alternative: Cosine instead of Sine ============
print("\n5. Computing 2D Cosine Function...")

cosine_function = torch.cos(frequency * (x + y))

# Gabor filter with cosine
gabor_filter_cos = gaussian * cosine_function

# Plot Cosine-based Gabor
plt.figure(figsize=(8, 6))
plt.imshow(gabor_filter_cos.cpu().numpy(), cmap='RdBu_r')
plt.title('Gabor Filter with Cosine (Gaussian × Cosine)')
plt.colorbar(label='Intensity')
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, 'gabor_filter_cosine.png'), dpi=100, bbox_inches='tight')
plt.show()

# ============ Summary ============
print("\n" + "=" * 50)
print("Part 1 Summary:")
print("=" * 50)
print(f"✓ Gaussian function shape: {gaussian.shape}")
print(f"✓ Gaussian max value: {gaussian.max().item():.4f}")
print(f"✓ Sine function range: [{sine_function.min().item():.4f}, {sine_function.max().item():.4f}]")
print(f"✓ Gabor filter max value: {gabor_filter.max().item():.4f}")
print(f"✓ Gabor filter min value: {gabor_filter.min().item():.4f}")
print("\nAll images saved as PNG files.")
print("Gabor filters are known to approximate mammalian visual receptive fields!")
print("=" * 50)
