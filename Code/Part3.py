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

# ============ Task 3.2: Standard Burning Ship View ============ 
Y, X = np.mgrid[-2.2:1.2:0.005, -3.0:3.0:0.005]

x = torch.Tensor(X).to(device)
y = torch.Tensor(Y).to(device)

c = torch.complex(x, y)
z = torch.zeros_like(c)
ns = torch.zeros_like(c)

z = z.to(device)
ns = ns.to(device)

ns = BurningShipSet(c, z, ns, max_iter=200)

fig = plt.figure(figsize=(16, 10))
plt.imshow(processFractal(ns.cpu().numpy()))
plt.title('Burning Ship Fractal (standard view)')
plt.tight_layout(pad=0)
plt.savefig(os.path.join(plot_dir, 'burning_ship_standard.png'), dpi=100, bbox_inches='tight')
plt.show()

# ============ Task 3.3: High-Resolution Zoom ============ 
Y_zoom, X_zoom = np.mgrid[-1.3:-0.6:0.002, -0.9:-0.1:0.002]

x_zoom = torch.Tensor(X_zoom).to(device)
y_zoom = torch.Tensor(Y_zoom).to(device)

c_zoom = torch.complex(x_zoom, y_zoom)
z_zoom = torch.zeros_like(c_zoom)
ns_zoom = torch.zeros_like(c_zoom)

ns_zoom = BurningShipSet(c_zoom, z_zoom, ns_zoom, max_iter=250)

fig_zoom = plt.figure(figsize=(16, 10))
plt.imshow(processFractal(ns_zoom.cpu().numpy()))
plt.title('Burning Ship Fractal (zoomed view)')
plt.tight_layout(pad=0)
plt.savefig(os.path.join(plot_dir, 'burning_ship_zoom.png'), dpi=100, bbox_inches='tight')
plt.show()


# ============ Task 3.4: Alternative View with Different Parameters ============ 
Y_alt, X_alt = np.mgrid[-2.0:0.8:0.004, -2.2:2.2:0.004]

x_alt = torch.Tensor(X_alt).to(device)
y_alt = torch.Tensor(Y_alt).to(device)

c_alt = torch.complex(x_alt, y_alt)
z_alt = torch.zeros_like(c_alt)
ns_alt = torch.zeros_like(c_alt)

ns_alt = BurningShipSet(c_alt, z_alt, ns_alt, max_iter=180)

fig_alt = plt.figure(figsize=(16, 10))
plt.imshow(processFractal(ns_alt.cpu().numpy()))
plt.title('Burning Ship Fractal (alternative region)')
plt.tight_layout(pad=0)
plt.savefig(os.path.join(plot_dir, 'burning_ship_alt.png'), dpi=100, bbox_inches='tight')
plt.show()