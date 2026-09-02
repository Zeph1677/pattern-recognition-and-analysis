# COMP3710 Lab 2 – Brain MRI Segmentation (UNet)

Pattern Recognition | Lab Demonstration 2 | COMP3710

This repository contains the practical work for **COMP3710 Lab Demonstration 2**. It now includes complete code for all four parts of the lab, plus English and Chinese Markdown write-ups. The centrepiece of this project is **Task 2 (UNet)** — a convolutional neural network for semantic segmentation of brain MRI slices from the **Preprocessed OASIS dataset**.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Project Parts](#project-parts)
  - [Part 1 – Discrete Fourier Transform](#part-1--discrete-fourier-transform)
  - [Part 2 – Eigenfaces (PCA + Random Forest)](#part-2--eigenfaces-pca--random-forest)
  - [Part 3 – CNNs](#part-3--cnns)
  - [Part 4 – Recognition: UNet Brain MRI Segmentation](#part-4--recognition-unet-brain-mri-segmentation)
- [Documentation](#documentation)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)

---

## Project Overview

This lab is designed to introduce the basics of artificial intelligence frameworks (TensorFlow/PyTorch) built on the same linear-algebraic foundations as NumPy. The work is organised into four parts:

1. **Discrete Fourier Transform (DFT)** — reconstructing a square wave from its Fourier harmonics and comparing naive `O(N²)` DFT with the fast `O(N log N)` FFT.
2. **Eigenfaces** — applying Principal Component Analysis (PCA) to human faces and classifying them with a Random Forest.
3. **CNNs** — building a CNN classifier on the LFW face dataset and a fast CIFAR-10 ResNet-18 model.
4. **Recognition (UNet)** — a UNet-based semantic segmentation network for brain MRI, the focus of this repository.

---

## Repository Structure

```
COMP3710_Demo2/
├── .gitignore                  # Ignores images, Temp/, and dataset archives
├── README.md                   # This file
├── COMP3710_Lab_2_2026.pdf     # The official lab specification
├── Code/
│   ├── Part1.py                # Part 1 – Discrete Fourier Transform
│   └── ...                     # (Parts 2–4 scripts)
├── txtFile/
│   └── COMP3710_Lab_2_2026.txt # Plain-text copy of the lab spec
├── Reports/
│   ├── Part1.md                # English report for Part 1
│   ├── Part2.md                # English report for Part 2
│   ├── Part3.md                # English report for Part 3
│   ├── Part4.md                # English report for Part 4
│   └── COMP3710_Lab2_中文作业说明.md # Full Chinese lab write-up
└── keras_png_slices_data/      # Extracted OASIS dataset (git-ignored)
  ├── keras_png_slices_train/       # 9,664 input MRI slices
  ├── keras_png_slices_seg_train/   # 9,664 segmentation masks
  ├── keras_png_slices_validate/    # 1,120 validation slices
  ├── keras_png_slices_seg_validate/ # 1,120 validation masks
  ├── keras_png_slices_test/        # 544 test slices
  └── keras_png_slices_seg_test/    # 544 test masks
```

> The extracted dataset and the original archive are excluded from version control via `.gitignore` to keep the repository lightweight.

---

## Dataset

The **Preprocessed OASIS dataset** is a collection of skull-stripped, preprocessed brain MRI slices from the Open Access Series of Imaging Studies (OASIS), pre-split for the COMP3710 course.

- **Format:** 256 × 256 grayscale PNG slices (`case_XXX_slice_YY.nii.png`).
- **Segmentation masks:** named with a `seg_` prefix (`seg_XXX_slice_YY.nii.png`) and paired to inputs by base name.
- **Label encoding:** masks contain the integer-coded values `{0, 85, 170, 255}` which map linearly to four tissue classes `{0, 1, 2, 3}` (factor of `85`).

| Split     | Image slices | Segmentation masks |
|-----------|--------------|--------------------|
| Train     | 9,664        | 9,664              |
| Validate  | 1,120        | 1,120              |
| Test      | 544          | 544                |
| **Total** | **11,328**   | **11,328**         |

### Preprocessing

To prepare the data for a categorical (one-hot) segmentation network:

1. **Normalise input** images from `[0, 255]` to `[0, 1]`.
2. **Remap segmentation labels** from `{0, 85, 170, 255}` to `{0, 1, 2, 3}` by dividing by `85`.
3. **One-hot encode** the labels into four channels (required for the categorical Dice loss / softmax output).

---

## Project Parts

### Part 1 – Discrete Fourier Transform

`Code/Part1.py` implements a DFT demonstration:

- Constructs a square wave and approximates it with an increasing number of Fourier harmonics.
- Implements a naive `O(N²)` DFT and compares it against NumPy's fast FFT (`np.fft.fft`).
- Times both implementations and visualises the resulting frequency spectrum, highlighting the odd harmonics of the square wave.

**Key questions addressed:** how adding higher-order harmonics sharpens the reconstructed square wave, and why the FFT (`O(N log N)`) vastly outperforms the naive DFT (`O(N²)`).

### Part 2 – Eigenfaces (PCA + Random Forest)

Using the "Labeled Faces in the Wild" (LFW) dataset:

- Computes a PCA basis via SVD on centred face data to extract **eigenfaces**.
- Projects faces into the low-dimensional "face space".
- Visualises the eigenfaces as a gallery and plots the variance explained (**compactness**).
- Trains a **Random Forest** classifier on the projected features and reports a classification report.

### Part 3 – CNNs

- **3.1 CNN Classifier** — a CNN (two 3×3 conv layers with 32 filters each plus dense layers) to classify LFW faces, using the Adam optimiser and categorical cross-entropy.
- **3.2 DAWNBench Challenge** — a fast CIFAR-10 classifier using a ResNet-18 style network, targeting >90% accuracy in a trainable time, optionally with mixed precision to reach 94%.

### Part 4 – Recognition: UNet Brain MRI Segmentation

The main contribution. A **UNet-style** convolutional network performs voxel-wise brain tissue segmentation on the OASIS dataset.

- **Input:** `256 × 256 × 1` normalised MRI slice.
- **Output:** `256 × 256 × 4` probability map (softmax), one channel per tissue class.
- **Loss:** categorical cross-entropy, with **Dice coefficient** used as the segmentation metric.
- **Architecture:** classic UNet with encoder/decoder blocks and skip connections to preserve spatial detail.
- **Target:** achieve a Dice score (`DSC`) greater than `0.9` over all labels, validated on the test set, with segmentation overlays visualised to justify the scores.

The implementation is in [Code/Part4.py](Code/Part4.py) and includes dataset pairing, one-hot mask handling, training, Dice evaluation, checkpointing, and inference visualisation.

---

## Documentation

- [English Part 1 report](Reports/Part1.md)
- [English Part 2 report](Reports/Part2.md)
- [English Part 3 report](Reports/Part3.md)
- [English Part 4 report](Reports/Part4.md)
- [Chinese full lab write-up](Reports/COMP3710_Lab2_中文作业说明.md)

---

## Installation

Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/Zeph1677/COMP3710_Demo2.git
cd COMP3710_Demo2
pip install -r requirements.txt
```

**Core dependencies:** `numpy`, `matplotlib`, `Pillow`, `scikit-learn`, `torch`, `torchvision`.

The current codebase is implemented in PyTorch for Parts 3 and 4, while Parts 1 and 2 use NumPy and scikit-learn.

---

## Usage

### Data Preparation

Ensure the OASIS dataset is extracted into the project root (or update the data paths in the segmentation scripts):

```text
keras_png_slices_data/
├── keras_png_slices_train/
├── keras_png_slices_seg_train/
├── keras_png_slices_validate/
├── keras_png_slices_seg_validate/
├── keras_png_slices_test/
└── keras_png_slices_seg_test/
```

### Running the scripts

```bash
# Part 1 – DFT demo
python Code/Part1.py

# Part 2 – Eigenfaces
python Code/Part2.py

# Part 3 – CNNs
python Code/Part3.py --mode all

# Part 4 – UNet segmentation
python Code/Part4.py --epochs 10 --batch-size 8

```

---

## Results

Quantitative metrics and qualitative outputs should be collected from the script runs on your local machine or lab environment:

- Part 1: DFT vs FFT timing comparison and spectrum plots.
- Part 2: Eigenface gallery, compactness plot, and classification report.
- Part 3: LFW CNN metrics and CIFAR-10 ResNet-18 accuracy.
- Part 4: Dice scores, checkpointed model, and segmentation overlays.

---

## Contributing

This project is part of a COMP3710 assessment. Contributions from collaborators are welcome but must follow the course's academic-integrity policy:

- Cite any external/AI-assisted code and web sources appropriately.
- Use clear, meaningful commit messages.
- Follow the style of existing code and keep documentation up to date.

---

## License

This project is created for educational purposes as part of the COMP3710 Pattern Recognition course at The University of Queensland.

