# Pattern Recognition and Analysis

This private portfolio archive collects pattern-recognition and image-processing
coursework completed at The University of Queensland in Semester 2, 2026.
The projects cover scientific computing, fractals, Fourier analysis, face
recognition, deep learning, generative models, and medical image segmentation
using Python and PyTorch.

The recommended exploration order is **Project 1 -> Project 2 -> Project 3**.

## Project Roadmap

### Project 1 - Fractals and PyTorch Fundamentals

Directory: [COMP3710-Demo1-fractals-and-pytorch/](COMP3710-Demo1-fractals-and-pytorch/)

Start here for:

- tensor operations and CPU/GPU computation;
- Gaussian functions, sinusoidal patterns, and Gabor filters; and
- Mandelbrot, Julia, and Burning Ship fractals with scientific visualization.

More details: [project README](COMP3710-Demo1-fractals-and-pytorch/README.md)

### Project 2 - Fourier Analysis, Recognition, and Generative Models

Directory: [COMP3710-Demo2-recognition-and-generative-models/](COMP3710-Demo2-recognition-and-generative-models/)

Start here for:

- discrete Fourier transforms, FFT timing, and signal reconstruction;
- PCA/eigenfaces, random forests, and CNN classification on LFW;
- CIFAR-10 classification and GPU training experiments; and
- VAE reconstruction, U-Net segmentation, and GAN image generation.

More details: [project README](COMP3710-Demo2-recognition-and-generative-models/README.md)

### Project 3 - 3D U-Net and Pelvic MRI Segmentation

Directory: [COMP3710-A1-3d-unet-pelvic-mri-segmentation/](COMP3710-A1-3d-unet-pelvic-mri-segmentation/)

Start here for:

- six-class pelvic MRI segmentation using the CSIRO HipMRI dataset;
- baseline and residual, deep-supervised 3D U-Net implementations;
- patient-disjoint evaluation, reproducible experiment records, and failure analysis; and
- the preserved original course PR snapshot alongside later development.

More details: [project README](COMP3710-A1-3d-unet-pelvic-mri-segmentation/README.md)

The [original submission snapshot](COMP3710-A1-3d-unet-pelvic-mri-segmentation/docs/original-pr68/README.md)
and [provenance notes](COMP3710-A1-3d-unet-pelvic-mri-segmentation/docs/PR68_PROVENANCE.md)
distinguish the assessed submission from subsequent experiments. Reported
results are historical source records; training was not repeated for this archive.

### Course Repository and Original Contribution

Directory: [COMP3710-course-pattern-analysis/](COMP3710-course-pattern-analysis/)

This directory preserves the `topic-recognition` branch of the original
PatternAnalysis-2026 fork, including the
[HipMRI contribution](COMP3710-course-pattern-analysis/recognition/HipMRI_3D_UNet_s4910970/README.md)
submitted through [course PR #68](https://github.com/shakes76/PatternAnalysis-2026/pull/68).
The course repository contains work by multiple students and upstream
contributors. Its other projects are retained as course context and must not
be attributed to the portfolio owner.

## Repository Notes

- Each project retains its own dependencies and usage instructions. Run code
  within the appropriate project directory; there is no shared environment.
- Original source repositories remain intact. Git histories are imported
  without squashing, preserving authorship, timestamps, and commit granularity.
- Imports use fetched GitHub commits, excluding uncommitted local changes.
  Exact branches, commits, and tree hashes are recorded in
  [the source manifest](docs/source-manifest.json).
- The course-directory files follow `topic-recognition`, which contains the
  original HipMRI contribution. The fetched `main` history is also retained
  through a history-only merge; its divergent content is not substituted into
  that directory.
- Assignment specifications, reports, notebooks, existing model checkpoints,
  generated figures, and supporting files are retained where tracked by the
  source repositories. External datasets and ignored outputs are not imported.
- Existing licences, attribution, and AI-use disclosures remain with their
  source projects. This archive does not impose a replacement licence on
  course materials or other contributors' work.
- The repository is private because it includes assessment-related and
  course-supplied materials. A separate content review is required before any
  future public release.
- Archiving verifies content and history preservation, not the accuracy of
  every inherited claim, the portability of every historical command, or
  successful execution on a new machine.

## About

Pattern recognition coursework for COMP3710. Includes Demo1 (fractals and
PyTorch), Demo2 (Fourier analysis, recognition, and generative models), A1
(3D U-Net pelvic MRI segmentation), and the original course contribution.
