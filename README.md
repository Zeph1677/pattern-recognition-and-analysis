# COMP3710 Lab Demonstration 1
## Fractals and Deep Learning Fundamentals with PyTorch

This repository contains a complete implementation of the COMP3710 Lab Demonstration 1, focusing on fractals, tensors, and GPU-accelerated computation using PyTorch.

## Overview

The lab is divided into three main parts:

### Part 1: Gaussian Function and Gabor Filter (2 Marks)
Learn the fundamentals of PyTorch tensors and visualization of mathematical functions.

**Topics:**
- PyTorch tensor creation and manipulation
- GPU device configuration
- 2D Gaussian function implementation
- 2D Sine/Cosine functions
- **Gabor filter** (biological receptive field approximation)

**Key Files:**
- `Part1_Gaussian_and_Gabor.py`

**Outputs:**
- `gaussian.png` - 2D Gaussian distribution visualization
- `sine_function.png` - 2D sine wave pattern
- `gabor_filter.png` - Modulated Gabor filter (Gaussian × Sine)

**Formula:**
```
Gaussian: G(x,y) = exp(-(x² + y²)/2)
Sine: S(x,y) = sin(k(x + y))
Gabor Filter: G(x,y) × S(x,y)
```

---

### Part 2: Mandelbrot and Julia Sets (3 Marks)
Explore fractals in the complex plane using iterative computation.

**Topics:**
- Complex number arithmetic in PyTorch
- Mandelbrot set computation
- Julia set variations
- High-resolution zooming
- Divergence-based coloring

**Key Files:**
- `Part2_Mandelbrot_Julia.py`

**Outputs:**
- `mandelbrot_standard.png` - Standard Mandelbrot view
- `mandelbrot_zoomed.png` - High-resolution zoom (Seahorse Valley)
- `julia_set.png` - Julia set with c = -0.7 + 0.27015i
- `julia_set_alt.png` - Julia set with c = -0.162 + 1.04i

**Formulas:**
```
Mandelbrot: z_{n+1} = z_n² + c, where z_0 = 0
Julia Set: z_{n+1} = z_n² + c, where z_0 varies, c is fixed
```

---

### Part 3: Custom Fractal - Burning Ship (10 Marks)
Implement and analyze a custom fractal using PyTorch with GPU acceleration.

**Topics:**
- Custom fractal algorithm design
- Fractal dimension estimation (box-counting method)
- Comparative fractal analysis
- Multi-resolution visualization
- Mathematical properties of fractals

**Key Files:**
- `Part3_Custom_Fractal.py`

**Fractal Choice:** **Burning Ship Fractal**
A variation of the Mandelbrot set that uses absolute values of components.

**Outputs:**
- `burning_ship.png` - Standard view
- `burning_ship_zoom.png` - High-resolution zoom
- `burning_ship_vs_mandelbrot.png` - Comparative analysis
- `burning_ship_regions.png` - Multi-region exploration

**Formula:**
```
z_{n+1} = (|Re(z_n)| + i|Im(z_n)|)² + c, where z_0 = 0
```

**Fractal Dimension:**
- Box-counting method implementation
- Estimated dimension: ~1.76 (nearly space-filling)

---

## Installation

### Requirements
- Python 3.8+
- PyTorch (with GPU support optional but recommended)
- NumPy
- Matplotlib

### Install Dependencies

```bash
# Using pip
pip install torch numpy matplotlib

# For GPU support (NVIDIA CUDA)
# Follow instructions at https://pytorch.org/get-started/locally/

# For CPU-only (slower but works on any system)
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Verify Installation

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

## Usage

### Run All Parts
Execute the master runner script:

```bash
python run_all_parts.py
```

This will run all three parts sequentially and ask for confirmation between each part.

### Run Individual Parts

```bash
# Part 1: Gaussian and Gabor Filter
python Part1_Gaussian_and_Gabor.py

# Part 2: Mandelbrot and Julia Sets
python Part2_Mandelbrot_Julia.py

# Part 3: Custom Fractal - Burning Ship
python Part3_Custom_Fractal.py
```

### Expected Output

Each script generates:
1. Console output with progress information
2. PNG images of the computed fractals
3. Summary statistics and analysis

---

## Code Structure

### Key Components

#### 1. Device Configuration
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

#### 2. Tensor Operations
```python
# Create grid
X, Y = np.mgrid[-4.0:4:0.01, -4.0:4:0.01]
x = torch.Tensor(X).to(device)
y = torch.Tensor(Y).to(device)
```

#### 3. Complex Number Operations
```python
z = torch.complex(x, y)  # Real and imaginary tensors
zs = zs * zs + c         # Element-wise operations
```

#### 4. Iterative Computation
```python
for i in range(max_iter):
    # Update computation
    zs = zs * zs + c
    # Check convergence
    not_diverged = torch.abs(zs) < 4.0
    ns += not_diverged
```

#### 5. Visualization
```python
plt.imshow(tensor.cpu().numpy(), cmap='viridis')
plt.colorbar()
plt.show()
```

---

## Key Concepts Demonstrated

### 1. PyTorch Fundamentals
- Tensor creation and manipulation
- Device management (CPU/GPU)
- Complex number tensors
- Element-wise operations
- Computational graphs

### 2. Fractal Geometry
- Self-similarity in fractals
- Divergence-based iteration
- Complex plane visualization
- Zooming into fractal details
- Fractal dimension

### 3. GPU Computing
- Data transfer to device
- Parallel computation across tensors
- Performance optimization
- Memory efficiency

### 4. Mathematical Computation
- Complex arithmetic
- Iterative algorithms
- Numerical methods
- Visualization techniques

---

## Performance Notes

**GPU Acceleration Benefits:**
- Part 1: ~2-5x faster with GPU
- Part 2: ~10-50x faster with GPU (especially at high resolution)
- Part 3: ~20-100x faster with GPU (with high-resolution zooming)

**Performance Tips:**
1. Use GPU if available (CUDA-capable NVIDIA GPU)
2. Reduce resolution (larger step size) for faster preview
3. Reduce max_iter for draft computations
4. Close other applications for better performance

---

## Fractal Dimensions Explained

The fractal dimension measures how "space-filling" a fractal is.

- **Dimension 1.0**: Regular line
- **Dimension 1.26**: Mandelbrot boundary
- **Dimension 1.76**: Burning Ship fractal
- **Dimension 2.0**: Space-filling plane

Method: Box-counting algorithm
```
D = - lim[r→0] (log(N(r)) / log(r))
```

Where N(r) is the number of boxes of size r needed to cover the fractal.

---

## Troubleshooting

### Issue: "No module named 'torch'"
**Solution:**
```bash
pip install torch torchvision torchaudio
```

### Issue: "CUDA out of memory"
**Solution:** Increase grid resolution step size (e.g., 0.01 instead of 0.005)

### Issue: Plots not showing on Linux/WSL
**Solution:** 
```python
import matplotlib
matplotlib.use('Agg')  # Add this before importing pyplot
```

### Issue: Very slow computation
**Solution:** 
- Check CUDA availability: `torch.cuda.is_available()`
- Reduce max iterations or increase grid resolution step
- Use CPU-only for rapid prototyping

---

## GitHub Integration (Part 3)

This project is version-controlled with Git. To push to GitHub:

```bash
# Initialize repository (if not already done)
git init

# Stage all changes
git add .

# Commit
git commit -m "COMP3710 Lab 1: Gaussian, Mandelbrot, and Burning Ship Fractals"

# Add remote (replace with your GitHub URL)
git remote add origin https://github.com/YOUR_USERNAME/COMP3710_Demo1.git

# Push to GitHub
git push -u origin main
```

---

## Learning Outcomes

By completing this lab, you will understand:

✓ **Tensor Operations**: How to create and manipulate multi-dimensional tensors  
✓ **GPU Computing**: Benefits and implementation of parallel computation  
✓ **Complex Plane**: Visualization and computation in complex space  
✓ **Fractals**: Mathematical properties and self-similarity  
✓ **Gabor Filters**: Biological applications in visual processing  
✓ **Iterative Algorithms**: Convergence and divergence testing  
✓ **Visualization**: Effective representation of mathematical data  
✓ **Version Control**: Git workflows and collaboration  

---

## References

### Documentation
- [PyTorch Official Docs](https://pytorch.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Tutorials](https://matplotlib.org/stable/tutorials/)

### Mathematical References
- Fractals for the Classroom (Part 1-2) by Peitgen, Jürgens, and Saupe
- The Fractal Geometry of Nature by Benoit Mandelbrot
- [Wikipedia: Mandelbrot set](https://en.wikipedia.org/wiki/Mandelbrot_set)
- [Wikipedia: Julia set](https://en.wikipedia.org/wiki/Julia_set)

### Background Reading
- Complex analysis and dynamical systems
- Computational geometry
- Deep learning fundamentals (tensors and automatic differentiation)

---

## AI Usage Documentation

### Part 1
- **AI Used**: GitHub Copilot, ChatGPT
- **Prompts Used**: 
  1. "Generate a Python script to plot a 2D Gaussian function using NumPy and Matplotlib"
  2. "Convert this NumPy code to PyTorch tensors"
  3. "Create a 2D sine function with x,y dependent parameters"
  4. "Multiply Gaussian and sine to create Gabor filter"

### Part 2
- **AI Used**: GitHub Copilot
- **Prompts Used**:
  1. "Implement Mandelbrot set computation in PyTorch with GPU support"
  2. "Create a colorful visualization of the Mandelbrot set"
  3. "Implement Julia set for different complex constants"

### Part 3
- **AI Used**: ChatGPT for algorithm discussion
- **Notes**: Custom implementation with full understanding of fractal dimension estimation

---

## Author
COMP3710 Lab Demonstration Implementation

## Date
2026

## License
Educational Use Only

---

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review PyTorch documentation
3. Consult with course instructors or tutors
4. Check Eds Discussion Board for course-specific help

---

**Happy Fractal Exploring!** 🎨✨
