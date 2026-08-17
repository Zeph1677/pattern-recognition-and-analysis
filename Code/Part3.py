import os
import numpy as np
import torch
import matplotlib.pyplot as plt

# Create Plot directory if it doesn't exist
plot_dir = os.path.join(os.path.dirname(__file__), '..', 'Plot')
os.makedirs(plot_dir, exist_ok=True)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============ Task 3.1: Custom Fractal Setup ============ 
# Burning Ship fractal: z_{n+1} = (|Re(z_n)| + i|Im(z_n)|)^2 + c
# This is a custom fractal that is visually distinct from the Mandelbrot set.

def processFractal(a):
    """Display an array of iteration counts as a colorful picture of a fractal."""
    a_cyclic = (6.28 * a / 20.0).reshape(list(a.shape) + [1])
    img = np.concatenate([10 + 20 * np.cos(a_cyclic), 30 + 50 * np.sin(a_cyclic), 155 - 80 * np.cos(a_cyclic)], 2)
    img[a == a.max()] = 0
    a = img
    a = np.uint8(np.clip(a, 0, 255))
    return a


def BurningShipSet(c, z, ns, max_iter=200):
    for i in range(max_iter):
        z = torch.complex(torch.abs(z.real), torch.abs(z.imag))
        z = z * z + c
        not_diverged = torch.abs(z) < 4.0
        ns += not_diverged
    return ns