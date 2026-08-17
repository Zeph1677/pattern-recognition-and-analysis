# Task 2.2 AI Reflection

## Summary
The AI-generated code provided a valid starting point for the Mandelbrot set and was able to run using PyTorch on the GPU. The core mathematical idea was correct: the Mandelbrot set is computed using the iterative formula

$$
z_{n+1} = z_n^2 + c
$$

where $c$ is the complex coordinate of the current pixel and $z_0 = 0$. This is the standard definition of the Mandelbrot set and is the correct mathematical basis for the implementation.

## Correctness of the code
The code correctly generated a grid of complex numbers and repeatedly updated the value of $z$ according to the Mandelbrot equation. The divergence check used the escape-time condition:

$$
|z| < 2
$$

which is equivalent to:

$$
|z|^2 < 4
$$

This is a well-known and accepted condition for determining whether a point is still bounded and therefore likely part of the Mandelbrot set. This check was implemented in the code using `torch.abs(zs_) < 4.0`, which is mathematically appropriate.

## Need for manual adjustment
Although the AI-generated code was largely correct, some modifications were still needed to satisfy the laboratory demonstration requirements. The first issue was that the standard view alone was not enough; the task required a higher-resolution fractal image. To achieve this, the grid spacing was reduced by lowering the `mgrid` step size. In other words, the program sampled a smaller region with a smaller interval, increasing the resolution and revealing finer structural details.

A second improvement was to zoom into a local region of the Mandelbrot set. This made it possible to observe self-similar features and more delicate fractal boundaries. This was done by choosing a smaller coordinate window in the complex plane and increasing the sampling density.

## Julia set modification
The code was also adapted to generate a Julia set instead of a Mandelbrot set. The difference between the two is that the Mandelbrot set uses the current complex coordinate as the parameter $c$, while the Julia set uses a fixed complex constant $c$ for the entire image. The update rule remains:

$$
z_{n+1} = z_n^2 + c
$$

but in the Julia case, $c$ is fixed and the starting value $z_0$ varies over the grid. This change was implemented by defining a fixed constant such as $c = -0.7 + 0.27015i$ and iterating the same formula across the selected region.

A second Julia parameter was also tested to provide a visual comparison between different Julia sets. This makes the demonstration more informative and helps make the concept easier to explain during the lab demonstration.

## Colour mapping
The colour mapping function converted the iteration count into RGB values using cosine and sine functions. This produced a clear and visually appealing fractal image and made the boundary regions much easier to observe. It increased the contrast between points that escaped quickly and points that remained bounded for longer periods.

## Conclusion
Overall, the AI-generated code was a strong initial version and correctly captured the mathematics behind the Mandelbrot set. However, manual changes were still necessary to meet the experimental requirements, including reducing the grid spacing, zooming into a local region, and converting the code to produce Julia sets. These refinements resulted in a much clearer and more complete demonstration of fractal generation and visualization.

## Demonstration checklist for Part 2.3
- Show a standard Mandelbrot set.
- Show a high-resolution zoomed Mandelbrot image using a smaller `mgrid` spacing.
- Focus on a particular region of the Mandelbrot set to reveal finer detail.
- Modify the code to display a Julia set instead of the Mandelbrot set.
- Use at least one classic Julia parameter, preferably with a second parameter for comparison.
