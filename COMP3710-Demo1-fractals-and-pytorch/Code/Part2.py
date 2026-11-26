# Task 2.1 code
import  torch
import  numpy as np

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Use  NumPy  to  create a 2D array of  complex  numbers  on [-2,2]x[-2,2]
Y, X = np.mgrid [ -1.3:1.3:0.005 ,  -2:1:0.005]

# load  into  PyTorch  tensors
x = torch.Tensor(X)
y = torch.Tensor(Y)
z = torch.complex(x, y) #important!
zs = z.clone() #Updated!
ns = torch.zeros_like(z)

# Transfer to GPU device
z = z.to(device)
zs = zs.to(device)
ns = ns.to(device)

# Mandelbrot Set
for i in range(200):
    # Compute the new values of z: z^2 + x
    zs_ = zs * zs + z
    # Have we diverged with this new value?
    not_diverged = torch.abs(zs_) < 4.0
    # Update variables to compute
    ns += not_diverged
    zs = zs_

import matplotlib.pyplot as plt
fig = plt.figure(figsize=(16, 10))
def processFractal(a):
    """Display an array of iteration counts as a colorful picture of a fractal."""
    a_cyclic = (6.28 * a / 20.0).reshape(list(a.shape) + [1])
    img = np.concatenate([10 + 20 * np.cos(a_cyclic), 30 + 50 * np.sin(a_cyclic), 155 - 80 * np.cos(a_cyclic)], 2)
    img[a == a.max()] = 0
    a = img
    a = np.uint8(np.clip(a, 0, 255))
    return a
plt.imshow(processFractal(ns.cpu().numpy()))
plt.tight_layout(pad=0)
plt.show()

#=======Task 2.3.1 High-resolution zoomed Mandelbrot===============
import os
plot_dir = os.path.join(os.path.dirname(__file__), '..', 'Plot')
os.makedirs(plot_dir, exist_ok=True)

def MandelbrotSet(zs, z, ns, max_iter=200):
    for i in range(max_iter):
        zs_ = zs * zs + z
        not_diverged = torch.abs(zs_) < 4.0
        ns += not_diverged
        zs = zs_
    return ns

Y_zoom, X_zoom = np.mgrid[-0.8:-0.4:0.0015, -0.9:-0.5:0.0015]

xx = torch.Tensor(X_zoom)
yy = torch.Tensor(Y_zoom)
z_zoom = torch.complex(xx, yy)

zs_zoom = z_zoom.clone()
ns_zoom = torch.zeros_like(z_zoom)

z_zoom = z_zoom.to(device)
zs_zoom = zs_zoom.to(device)
ns_zoom = ns_zoom.to(device)

fig_zoom = plt.figure(figsize=(16, 10))
plt.imshow(processFractal(MandelbrotSet(zs_zoom, z_zoom, ns_zoom).cpu().numpy()))
plt.savefig(os.path.join(plot_dir, 'Mandelbrot Fractal (zoomed).png'), dpi=100, bbox_inches='tight')
plt.show()

#=======Task 2.3.2 Julia Set Function===============

# # Choose a fixed complex constant for the Julia set
# c = torch.complex(
#     torch.tensor(-0.162, device=device), #实部
#     torch.tensor(1.04, device=device) #虚部
# )
c_real = torch.tensor(-0.7, device=device)
c_imag = torch.tensor(0.27015, device=device)
c = torch.complex(c_real, c_imag)

def JuliaSet(zs, z, c, ns, max_iter=200):
    for i in range(max_iter):
        zs_ = zs * zs + c  
        not_diverged = torch.abs(zs_) < 4.0
        ns += not_diverged
        zs = zs_
    return ns

Y_julia, X_julia = np.mgrid[-1.5:1.5:0.005, -1.5:1.5:0.005]  

xxx = torch.Tensor(X_julia)
yyy = torch.Tensor(Y_julia)
z_julia = torch.complex(xxx, yyy)

zs_julia = z_julia.clone()
ns_julia = torch.zeros_like(z_julia)

z_julia = z_julia.to(device)
zs_julia = zs_julia.to(device)
ns_julia = ns_julia.to(device)
fig_julia = plt.figure(figsize=(16, 10))
plt.imshow(processFractal(JuliaSet(zs_julia, z_julia, c, ns_julia).cpu().numpy()))
plt.savefig(os.path.join(plot_dir, 'Julia set.png'), dpi=100, bbox_inches='tight')
plt.show()