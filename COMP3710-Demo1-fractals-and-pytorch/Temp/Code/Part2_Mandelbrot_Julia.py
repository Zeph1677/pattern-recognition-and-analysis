"""
COMP3710 Lab Demonstration 1 - Part 2
Mandelbrot and Julia Sets using PyTorch
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os

# Create Plot directory if it doesn't exist
plot_dir = os.path.join(os.path.dirname(__file__), '..', 'Plot')
os.makedirs(plot_dir, exist_ok=True)

# ============ Part 2.1: Setup ============
print("=" * 50)
print("Part 2: Mandelbrot and Julia Sets")
print("=" * 50)

# Import libraries
print("\n1. Setting up PyTorch environment...")

# Check PyTorch version
print(f"PyTorch Version: {torch.__version__}")

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============ Part 2.2: Mandelbrot Set Function ============
def compute_mandelbrot(x_min, x_max, y_min, y_max, resolution, max_iter=200):
    """
    Compute the Mandelbrot set
    
    Args:
        x_min, x_max, y_min, y_max: Bounds of the region
        resolution: Grid spacing (smaller = higher resolution)
        max_iter: Maximum iterations
    
    Returns:
        ns: Tensor containing iteration counts for each pixel
    """
    print(f"\nComputing Mandelbrot Set (resolution: {resolution})...")
    
    # Use NumPy to create a 2D array of complex numbers
    Y, X = np.mgrid[y_min:y_max:resolution, x_min:x_max:resolution]
    
    # Load into PyTorch tensors
    x = torch.Tensor(X)
    y = torch.Tensor(Y)
    
    # Create complex tensor
    z = torch.complex(x, y)
    zs = z.clone()
    ns = torch.zeros_like(z)
    
    # Transfer to GPU device
    z = z.to(device)
    zs = zs.to(device)
    ns = ns.to(device)
    
    # Mandelbrot Set computation: z_{n+1} = z_n^2 + c
    for i in range(max_iter):
        # Compute new values of z
        zs_ = zs * zs + z
        
        # Check if not diverged (magnitude < 4)
        not_diverged = torch.abs(zs_) < 4.0
        
        # Update variables
        ns += not_diverged
        zs = zs_
    
    return ns

# ============ Part 2.3: Visualization Function ============
def process_fractal(a):
    """
    Display an array of iteration counts as a colorful fractal image
    
    Args:
        a: numpy array containing iteration counts
    
    Returns:
        img: RGB image array
    """
    a_cyclic = (6.28 * a / 20.0).reshape(list(a.shape) + [1])
    img = np.concatenate([
        10 + 20 * np.cos(a_cyclic),
        30 + 50 * np.sin(a_cyclic),
        155 - 80 * np.cos(a_cyclic)
    ], 2)
    img[a == a.max()] = 0
    img = np.uint8(np.clip(img, 0, 255))
    return img

# ============ Part 2.4: Standard Mandelbrot Set ============
print("\n2. Computing standard Mandelbrot Set...")

# Create grid and compute Mandelbrot
ns_mandelbrot = compute_mandelbrot(
    x_min=-2.0, 
    x_max=1.0, 
    y_min=-1.3, 
    y_max=1.3, 
    resolution=0.005,  # Standard resolution
    max_iter=200
)

# Convert to numpy and process
mandelbrot_image = process_fractal(ns_mandelbrot.cpu().numpy())

# Plot standard Mandelbrot
fig = plt.figure(figsize=(14, 10))
plt.imshow(mandelbrot_image)
plt.title('Mandelbrot Set (Standard View)', fontsize=14, fontweight='bold')
plt.axis('off')
plt.tight_layout(pad=0)
plt.savefig(os.path.join(plot_dir, 'mandelbrot_standard.png'), dpi=100, bbox_inches='tight')
plt.show()

# ============ Part 2.5: High-Resolution Mandelbrot (Zoomed) ============
print("\n3. Computing high-resolution Mandelbrot Set (zoomed region)...")

# Zoom into an interesting region (seahorse valley)
ns_mandelbrot_zoom = compute_mandelbrot(
    x_min=-0.75, 
    x_max=-0.73, 
    y_min=0.11, 
    y_max=0.13, 
    resolution=0.0001,  # Higher resolution
    max_iter=256
)

# Convert and process
mandelbrot_zoom_image = process_fractal(ns_mandelbrot_zoom.cpu().numpy())

# Plot zoomed Mandelbrot
fig = plt.figure(figsize=(14, 10))
plt.imshow(mandelbrot_zoom_image)
plt.title('Mandelbrot Set (High Resolution - Seahorse Valley)', fontsize=14, fontweight='bold')
plt.axis('off')
plt.tight_layout(pad=0)
plt.savefig(os.path.join(plot_dir, 'mandelbrot_zoomed.png'), dpi=100, bbox_inches='tight')
plt.show()

# ============ Part 2.6: Julia Set Function ============
def compute_julia(c_real, c_imag, x_min, x_max, y_min, y_max, resolution, max_iter=200):
    """
    Compute the Julia Set for a given complex constant c
    
    Args:
        c_real, c_imag: Real and imaginary parts of the complex constant
        x_min, x_max, y_min, y_max: Bounds of the region
        resolution: Grid spacing
        max_iter: Maximum iterations
    
    Returns:
        ns: Tensor containing iteration counts for each pixel
    """
    print(f"\nComputing Julia Set (c = {c_real} + {c_imag}i, resolution: {resolution})...")
    
    # Create grid
    Y, X = np.mgrid[y_min:y_max:resolution, x_min:x_max:resolution]
    
    # Load into PyTorch tensors
    x = torch.Tensor(X)
    y = torch.Tensor(Y)
    
    # Create complex tensor for z (the variables)
    zs = torch.complex(x, y)
    
    # Constant c
    c = torch.complex(torch.full_like(x, c_real), torch.full_like(y, c_imag))
    
    # Counter for iterations
    ns = torch.zeros_like(zs, dtype=torch.float32)
    
    # Transfer to device
    zs = zs.to(device)
    c = c.to(device)
    ns = ns.to(device)
    
    # Julia Set computation: z_{n+1} = z_n^2 + c (but z is the variable, not c)
    for i in range(max_iter):
        # Compute new z
        zs_ = zs * zs + c
        
        # Check if not diverged
        not_diverged = torch.abs(zs_) < 4.0
        
        # Update
        ns += not_diverged
        zs = zs_
    
    return ns

# ============ Part 2.7: Standard Julia Set ============
print("\n4. Computing Julia Set (classic)...")

# Julia set with c = -0.7 + 0.27015j (classic shape)
ns_julia = compute_julia(
    c_real=-0.7,
    c_imag=0.27015,
    x_min=-1.5,
    x_max=1.5,
    y_min=-1.2,
    y_max=1.2,
    resolution=0.005,
    max_iter=200
)

# Convert and process
julia_image = process_fractal(ns_julia.cpu().numpy())

# Plot Julia set
fig = plt.figure(figsize=(14, 10))
plt.imshow(julia_image)
plt.title('Julia Set (c = -0.7 + 0.27015i)', fontsize=14, fontweight='bold')
plt.axis('off')
plt.tight_layout(pad=0)
plt.savefig(os.path.join(plot_dir, 'julia_set.png'), dpi=100, bbox_inches='tight')
plt.show()

# ============ Part 2.8: Alternative Julia Set ============
print("\n5. Computing Julia Set (alternative parameter)...")

# Julia set with different c parameter
ns_julia_alt = compute_julia(
    c_real=-0.162,
    c_imag=1.04,
    x_min=-1.5,
    x_max=1.5,
    y_min=-1.2,
    y_max=1.2,
    resolution=0.005,
    max_iter=256
)

julia_alt_image = process_fractal(ns_julia_alt.cpu().numpy())

fig = plt.figure(figsize=(14, 10))
plt.imshow(julia_alt_image)
plt.title('Julia Set (c = -0.162 + 1.04i)', fontsize=14, fontweight='bold')
plt.axis('off')
plt.tight_layout(pad=0)
plt.savefig(os.path.join(plot_dir, 'julia_set_alt.png'), dpi=100, bbox_inches='tight')
plt.show()

# ============ Summary ============
print("\n" + "=" * 50)
print("Part 2 Summary:")
print("=" * 50)
print(f"✓ Mandelbrot set computed: {ns_mandelbrot.shape}")
print(f"✓ Mandelbrot zoomed computed with higher resolution")
print(f"✓ Julia set computed with c = -0.7 + 0.27015i")
print(f"✓ Alternative Julia set computed with c = -0.162 + 1.04i")
print(f"\nDevice used: {device}")
print("All fractal images saved as PNG files.")
print("\nKey concepts demonstrated:")
print("- Complex number arithmetic in PyTorch")
print("- Iterative divergence testing")
print("- GPU acceleration for parallel computation")
print("- Zooming into fractal regions for self-similarity")
print("=" * 50)
