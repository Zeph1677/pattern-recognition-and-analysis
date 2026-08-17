#REF: ChatGPT helps me to set global variables for the project
# Create Plot directory if it doesn't exist
import os
plot_dir = os.path.join(os.path.dirname(__file__), '..', 'Plot')
os.makedirs(plot_dir, exist_ok=True)

# Task 1.1 code
import torch
import numpy as np

print("PyTorch  Version:", torch.__version__)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)
# grid  for  computing  image , subdivide  the  space
X, Y = np.mgrid [ -4.0:4:0.01 ,  -4.0:4:0.01]

# load  into  PyTorch  tensors
x = torch.Tensor(X)
y = torch.Tensor(Y)

# Transfer to GPU device
x = x.to(device)
y = y.to(device)

# Compute Gaussian function: exp(-r^2/2) where r^2 = x^2 + y^2
gaussian = torch.exp(-(x**2 + y**2) / 2.0)

# Plot
import matplotlib.pyplot as plt
plt.imshow(gaussian.cpu().numpy())
plt.tight_layout()
plt.show()

# ============ Part 1.1.2: 2D Sine Function ============
#REF: ChatGPT helps me to code the 2D sine function using PyTorch tensors

# Frequency parameter to control stripe density
frequency = 5.0 
sine_function = torch.sin(frequency * (x + y))

plt.figure(figsize=(8, 6))
plt.imshow(sine_function.cpu().numpy(), cmap="RdBu_r")
plt.title("2D Sine Function")
plt.colorbar(label="Amplitude")
plt.savefig(os.path.join(plot_dir, 'sine_function.png'), dpi=100, bbox_inches='tight')
plt.tight_layout()
plt.show()

# ============ Part 1.1.3.1: cosine function ============
cosine_function = torch.cos(frequency * (x + y))

plt.figure(figsize=(8, 6))
plt.imshow(cosine_function.cpu().numpy(), cmap="RdBu_r")
plt.title("2D Cosine Function")
plt.colorbar(label="Amplitude")
plt.savefig(os.path.join(plot_dir, 'cosine_function.png'), dpi=100, bbox_inches='tight')
plt.tight_layout()
plt.show()

# ============ Part 1.1.3.2: Gabor Filter (Modulation) ============

# gabor_filter_cos = gaussian * cosine_function
gabor_filter_sin = gaussian * sine_function

plt.figure(figsize=(8, 6))
# plt.imshow(gabor_filter_cos.cpu().numpy(), cmap="RdBu_r")
plt.imshow(gabor_filter_sin.cpu().numpy(), cmap="RdBu_r")
plt.title("Gabor Filter")
plt.colorbar(label="Amplitude")
plt.savefig(os.path.join(plot_dir, 'gabor_filter.png'), dpi=100, bbox_inches='tight')
plt.tight_layout()
plt.show()