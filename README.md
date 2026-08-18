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
- 2D Sine functions with frequency modulation

**Key Files:**

- [Code/Part1.py](Code/Part1.py)

**Outputs (saved in Plot/):**

- `gaussian.png` - 2D Gaussian distribution visualization
- `sine_function.png` - 2D sine wave pattern with frequency modulation

**Formula:**

```
Gaussian: G(x,y) = exp(-(x² + y²)/2)
Sine: S(x,y) = sin(frequency × (x + y))
```

---

### Part 2: Mandelbrot Set Exploration (3 Marks)

Explore fractals in the complex plane using iterative computation.

**Topics:**

- Complex number arithmetic in PyTorch
- Mandelbrot set computation and visualization
- Divergence-based iteration counting
- Colorful fractal rendering
- GPU-accelerated computation

**Key Files:**

- [Code/Part2.py](Code/Part2.py)

**Outputs (saved in Plot/):**

- `mandelbrot_standard.png` - Standard Mandelbrot set visualization
- Additional zoomed and variant visualizations

**Formulas:**

```
Mandelbrot: z_{n+1} = z_n² + c, where z_0 = 0
Complex plane: z = x + iy, where (x,y) ∈ [-2,1] × [-1.3,1.3]
```

---

### Part 3: Custom Fractal - Burning Ship (10 Marks)

Implement and analyze a custom fractal using PyTorch with GPU acceleration.

**Topics:**

- Custom fractal algorithm design (Burning Ship fractal)
- Iterative computation with absolute value operators
- GPU-accelerated parallel computation
- Divergence detection and iteration counting

**Key Files:**

- [Code/Part3.py](Code/Part3.py)

**Fractal Choice:** **Burning Ship Fractal**
A variation of the Mandelbrot set that uses absolute values of the real and imaginary components, creating a distinctly different fractal structure.

**Outputs (saved in Plot/):**

- `burning_ship_standard.png` - Standard view
- `burning_ship_zoomed.png` - High-resolution zoomed regions
- Comparative visualizations with Mandelbrot set

**Formula:**

```
z_{n+1} = (|Re(z_n)| + i|Im(z_n)|)² + c, where z_0 = 0
Iteration count determines pixel coloration
```

**Key Characteristics:**

- Asymmetric structure due to absolute value operations
- Dense boundary regions
- Self-similar properties at different zoom levels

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

### Run Individual Parts

```bash
# Part 1: Gaussian Function and Sine Waves
python Code/Part1.py

# Part 2: Mandelbrot Set
python Code/Part2.py

# Part 3: Custom Fractal - Burning Ship
python Code/Part3.py
```

### Run All Parts (if master script exists)

Check [Temp/Code/run_all_parts.py](Temp/Code/run_all_parts.py) for coordinated execution:

```bash
python Temp/Code/run_all_parts.py
```

## Project Structure

```
COMP3710_Demo1/
├── Code/                          # Main implementation files
│   ├── Part1.py                  # Gaussian and sine functions
│   ├── Part2.py                  # Mandelbrot set
│   ├── Part3.py                  # Burning Ship fractal
│   └── Part2_2_AI_Reflection.md  # AI usage reflection
├── Temp/Code/                     # Reference implementations
│   ├── Part1_Gaussian_and_Gabor.py
│   ├── Part2_Mandelbrot_Julia.py
│   ├── Part3_Custom_Fractal.py
│   ├── requirements.txt
│   └── run_all_parts.py
├── Plot/                          # Output directory for generated images
├── txtFile/                       # Documentation files
└── README.md                      # This file
```

---

## Code Structure

### Key Components

#### 1. Device Configuration

```python
# Automatically select GPU if available, otherwise use CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)
```

#### 2. Grid Creation for 2D Computation

```python
# Create grid spanning [-4, 4] × [-4, 4] with step 0.01
X, Y = np.mgrid[-4.0:4:0.01, -4.0:4:0.01]

# Convert to PyTorch tensors and transfer to device
x = torch.Tensor(X).to(device)
y = torch.Tensor(Y).to(device)
```

#### 3. Complex Number Operations (Part 2, Part 3)

```python
# Create complex tensor from real and imaginary parts
z = torch.complex(x, y)

# Element-wise complex operations
z = z * z + c  # Mandelbrot/Julia iteration
```

#### 4. Iterative Fractal Computation

```python
for i in range(max_iter):
    zs = zs * zs + c              # Update computation
    not_diverged = torch.abs(zs) < 4.0  # Check divergence
    ns += not_diverged            # Count iterations
```

#### 5. Visualization and Output

```python
def processFractal(a):
    """Convert iteration counts to colorful RGB image"""
    a_cyclic = (6.28 * a / 20.0).reshape(list(a.shape) + [1])
    img = np.concatenate([
        10 + 20 * np.cos(a_cyclic),
        30 + 50 * np.sin(a_cyclic),
        155 - 80 * np.cos(a_cyclic)
    ], 2)
    return np.uint8(np.clip(img, 0, 255))

# Display and save
plt.imshow(processFractal(ns.cpu().numpy()))
plt.savefig(os.path.join(plot_dir, 'output.png'))
```

---

## Key Concepts Demonstrated

### 1. PyTorch Tensor Operations

- Tensor creation from NumPy arrays
- Device management (CPU/GPU) with `.to(device)`
- Complex number tensors with `torch.complex()`
- Element-wise operations and broadcasting

### 2. Fractal Mathematics

- **Mandelbrot Set**: Iterative computation in complex plane
- **Burning Ship Fractal**: Modified iteration with absolute values
- Divergence detection for determining fractal boundaries
- Iteration counting for visualization

### 3. GPU Acceleration

- Automatic dispatching to CUDA when available
- Parallel tensor operations across entire grid
- Significant performance improvement for large computations

### 4. Scientific Visualization

- Converting iteration counts to color images
- Cyclic color mapping for continuous visualization
- Saving high-quality PNG output

---

## Performance Notes

**GPU Acceleration Benefits:**

- Part 1: ~2-5x faster with GPU compared to CPU
- Part 2: ~10-50x faster with GPU (higher resolution → greater benefit)
- Part 3: ~20-100x faster with GPU (especially for high-resolution zooms)

**Performance Optimization Tips:**

1. **Use GPU if available**: Check with `torch.cuda.is_available()`
2. **Reduce grid resolution**: Use larger step size (e.g., 0.02 instead of 0.005) for faster preview
3. **Reduce max iterations**: Lower `max_iter` value for draft computations
4. **Monitor memory**: Watch CUDA memory usage for very high resolutions
5. **Close other applications**: Frees up system resources for computation
6. **Profile before optimizing**: Identify actual bottlenecks

---

## References

### Official Documentation

- [PyTorch Documentation](https://pytorch.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Tutorials](https://matplotlib.org/stable/tutorials/)

### Mathematical Resources

- [Wikipedia: Mandelbrot set](https://en.wikipedia.org/wiki/Mandelbrot_set)
- [Wikipedia: Burning Ship fractal](https://en.wikipedia.org/wiki/Burning_Ship_fractal)
- *The Fractal Geometry of Nature* by Benoit Mandelbrot
- Complex analysis and dynamical systems resources

---

## Support

For questions or issues:

1. Review the troubleshooting section above
2. Check PyTorch official documentation
3. Consult course materials in [txtFile/](txtFile/)
4. Contact course instructors or teaching assistants

---

## Troubleshooting

### Issue: "No module named 'torch'"

**Solution:**

```bash
pip install torch torchvision torchaudio
# Or with CPU only:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Issue: "CUDA out of memory"

**Solution:**

- Increase grid resolution step size (e.g., 0.02 instead of 0.005)
- Reduce image dimensions
- Reduce maximum iterations

### Issue: Plots not displaying (Linux/WSL)

**Solution:** Add before importing pyplot:

```python
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
```

### Issue: CUDA device not detected

**Solution:**

```python
# Check CUDA availability
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

# Fall back to CPU (automatic in code)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### Issue: Computation is very slow

**Solution:**

- Verify GPU is being used: `print(torch.cuda.is_available())`
- Check iteration count and resolution
- Use smaller preview region before full render

## Python Packages

The project requires the following packages (see [Temp/Code/requirements.txt](Temp/Code/requirements.txt)):

- **torch >= 2.0.0** - PyTorch framework for GPU-accelerated computation
- **numpy >= 1.21.0** - Numerical computing library
- **matplotlib >= 3.4.0** - Visualization and plotting

Install all dependencies:

```bash
pip install -r Temp/Code/requirements.txt
```

## Learning Outcomes

By completing this lab, you will understand:

✓ **Tensor Operations**: Create, manipulate, and transfer tensors between CPU and GPU
✓ **GPU Computing**: Leverage parallel computation for mathematical operations
✓ **Complex Numbers**: Implement complex arithmetic in PyTorch for fractal computation
✓ **Fractals**: Understand properties and visualization of Mandelbrot and Burning Ship sets
✓ **Iterative Algorithms**: Implement and optimize convergence/divergence detection
✓ **Visualization**: Convert computational results into meaningful visual representations
✓ **Performance Optimization**: Optimize code for GPU acceleration and efficiency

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

This project was developed with assistance from AI tools to explore and implement fractal visualization using PyTorch.

### Part 1: Gaussian and Sine Functions

- **AI Tools Used**: GitHub Copilot, ChatGPT
- **Key Assistance**:
  - NumPy to PyTorch tensor conversion
  - Parameter optimization for visualization
  - Output format selection and colormap tuning

### Part 2: Mandelbrot Set Computation

- **AI Tools Used**: GitHub Copilot
- **Key Assistance**:
  - Complex number tensor operations
  - Iteration algorithm optimization
  - Colorful fractal visualization techniques

### Part 3: Burning Ship Fractal Implementation

- **AI Tools Used**: ChatGPT for algorithm discussion
- **Key Assistance**:
  - Custom fractal algorithm design
  - Absolute value operator implementation
  - GPU performance optimization

**Note**: All AI assistance was used to accelerate development while maintaining full understanding of underlying algorithms.

---

## Author

COMP3710 Lab Demonstration Implementation

## Date

August 2026

## License

Educational Use Only

---

**Happy Fractal Exploring!** ✨
