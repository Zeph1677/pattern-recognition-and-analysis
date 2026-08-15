# Task 1.1 code
import torch
import numpy as np

print("PyTorch  Version:", torch.__version__)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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
# plt.show()
