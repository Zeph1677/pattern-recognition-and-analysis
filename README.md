# COMP3710 Lab Demonstration 2

Pattern Recognition | Lab 2 | University of Queensland

This repository contains my implementation for **COMP3710 Lab Demonstration 2**.
It is organized to match the official lab tasks and marking criteria from:

- [txtFile/COMP3710_Lab_2_2026_v2.01.txt](txtFile/COMP3710_Lab_2_2026_v2.01.txt)

The project covers all four parts:

1. Part 1: Discrete Fourier Transform (DFT)
2. Part 2: Eigenfaces (PCA + Random Forest)
3. Part 3: CNNs (LFW classifier + CIFAR-10 challenge)
4. Part 4: Recognition tasks (VAE, UNet, GAN)

---

## 1. Lab Requirement Mapping

### Part 1 (1 mark): DFT

Requirement summary:

- Reconstruct square waves from odd harmonics.
- Compare naive DFT vs FFT timing.
- Re-implement core functions using a DL framework (PyTorch/TF) and compare speed.

Repository mapping:

- [Code/File/Part1.py](Code/File/Part1.py)
- [Code/File/Part1_torch.py](Code/File/Part1_torch.py)
- [Code/File/Part1.md](Code/File/Part1.md)

### Part 2 (1 mark): Eigenfaces

Requirement summary:

- Build PCA/eigenfaces using LFW.
- Plot eigenfaces and compactness (explained variance).
- Train/evaluate a Random Forest classifier in PCA subspace.

Repository mapping:

- [Code/File/Part2.py](Code/File/Part2.py)
- [Code/File/Part2.md](Code/File/Part2.md)

### Part 3 (5 marks): CNNs

Requirement summary:

- 3.1: CNN for LFW with two 3x3 conv layers (32 filters each).
- 3.2: Fast CIFAR-10 model (DAWNBench-style goals):
  - >90% accuracy
  - Demonstrable inference + one training epoch on Rangpur
  - Optional stretch: ~94% with mixed precision and strong training efficiency

Repository mapping:

- [Code/Part 3/Part3_1.py](Code/Part%203/Part3_1.py)
- [Code/Part 3/Part3_2.py](Code/Part%203/Part3_2.py)
- [Code/Part 3/Part3.ipynb](Code/Part%203/Part3.ipynb)
- [Code/Part 3/Part3.md](Code/Part%203/Part3.md)

Verified Rangpur result (job 591959, NVIDIA A100-PCIE-40GB): the 100-epoch,
mixed-precision ResNet-18 run used channels-last tensors and `torch.compile`.
The validation-selected checkpoint (epoch 100) obtained **94.64%** accuracy
and **0.2096** loss on the held-out 10,000-image CIFAR-10 test set. Total
training time was **472.6 s** and full-test inference took **1.3 s**. This
exceeds the >90% target, but it does not meet a 360-second training-time
target. The complete job output is retained at
[tests/rangpur_part3/logs/part3_fast_591959.out](tests/rangpur_part3/logs/part3_fast_591959.out).

The earlier job 591718 reached 94.74% test accuracy in 646.3 s under a
different run. It is retained as supporting evidence rather than used as the
headline result.

### Part 4 (up to 8 marks): Recognition

Requirement summary:

- 4.1: Git short course completion.
- 4.2/4.4: Recognition tasks with progressive difficulty:
  - Task 1 (VAE)
  - Task 2 (UNet, categorical segmentation, target DSC > 0.9 per label)
  - Task 3 (GAN, realistic brain generation)
- 4.5: Good GitHub practices, documentation quality, and code quality.

Repository mapping:

- [Code/Part 4/Part4_L1_VAE.py](Code/Part%204/Part4_L1_VAE.py)
- [Code/Part 4/Part4_L2_UNet.py](Code/Part%204/Part4_L2_UNet.py)
- [Code/Part 4/Part4_L3_GAN.py](Code/Part%204/Part4_L3_GAN.py)
- [Code/Part 4/Part4.ipynb](Code/Part%204/Part4.ipynb)
- [Code/Part 4/Part4.md](Code/Part%204/Part4.md)

Verified Rangpur result (job 591596, NVIDIA A100-PCIE-40GB): all three
scripts completed on the supplied OASIS data. The 80-epoch UNet selected by
validation achieved a test mean DSC of **0.9798**; its per-class hard DSC was
**[0.9991, 0.9744, 0.9651, 0.9806]**, so every class exceeds the strict >0.9
criterion. The VAE completed 50 epochs and saved its checkpoint and
reconstruction/manifold artefacts. The GAN completed 100 epochs and saved
checkpoints, fixed-noise samples and a loss curve; realism and anatomical
diversity remain visual assessment items, not claims inferred from loss alone.
See [tests/rangpur_part4/logs/part4_591596.out](tests/rangpur_part4/logs/part4_591596.out).

---

## 2. Repository Structure

```text
COMP3710_Demo2/
├── README.md
├── requirements.txt
├── Code/
│   ├── Part1.ipynb
│   ├── Part2.ipynb
│   ├── File/
│   │   ├── Part1.py
│   │   ├── Part1_torch.py
│   │   ├── Part1.md
│   │   ├── Part2.py
│   │   └── Part2.md
│   ├── Part 3/
│   │   ├── Part3_1.py
│   │   ├── Part3_2.py
│   │   ├── Part3.ipynb
│   │   └── Part3.md
│   └── Part 4/
│       ├── Part4_L1_VAE.py
│       ├── Part4_L2_UNet.py
│       ├── Part4_L3_GAN.py
│       ├── Part4.ipynb
│       └── Part4.md
├── data/
│   ├── cifar-10-batches-py/
│   └── keras_png_slices_data/
├── txtFile/
│   ├── COMP3710_Lab_2_2026.txt
│   └── COMP3710_Lab_2_2026_v2.01.txt
└── Temp/
```

---

## 3. Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Main packages used:

- numpy
- matplotlib
- scikit-learn
- pillow
- torch
- torchvision

---

## 4. Dataset Notes

### LFW (Parts 2 and 3.1)

- Loaded via `sklearn.datasets.fetch_lfw_people` in code.

### CIFAR-10 (Part 3.2)

- Local path: [data/cifar-10-batches-py](data/cifar-10-batches-py)

### OASIS MRI Slices (Part 4)

- Local path: [data/keras_png_slices_data](data/keras_png_slices_data)
- Typical split folders:
  - `keras_png_slices_train` / `keras_png_slices_seg_train`
  - `keras_png_slices_validate` / `keras_png_slices_seg_validate`
  - `keras_png_slices_test` / `keras_png_slices_seg_test`

For UNet segmentation, masks should be handled as categorical labels (one-hot target path in the training pipeline).

---

## 5. How To Run

Run from project root.

### Part 1

```bash
python Code/File/Part1.py
python Code/File/Part1_torch.py
```

### Part 2

```bash
python Code/File/Part2.py
```

### Part 3

```bash
python "Code/Part 3/Part3_1.py"
python "Code/Part 3/Part3_2.py"
```

### Part 4

```bash
python "Code/Part 4/Part4_L1_VAE.py"
python "Code/Part 4/Part4_L2_UNet.py"
python "Code/Part 4/Part4_L3_GAN.py"
```

---

## 6. Demonstration Checklist (Aligned to Lab Sheet)

Before live demo, prepare:

1. Part 1 results:
   - Harmonic reconstruction plots
   - DFT vs FFT timing comparison
   - DL tensor implementation timing comparison
2. Part 2 results:
   - Eigenface gallery
   - Compactness curve
   - Random Forest classification report
3. Part 3 results:
   - LFW CNN training/evaluation evidence
   - CIFAR-10 accuracy evidence (>90% target)
   - Ability to run inference and one training epoch on required compute environment
4. Part 4 results:
   - VAE manifold or latent visualization
   - UNet segmentation with DSC evidence and sample visual outputs
   - GAN generated image samples and training evidence
5. Repository quality:
   - Meaningful commit history
   - Clear documentation
   - Readable and structured code

---

## 7. Academic Integrity and AI Usage

This project may use AI tools as learning assistants, consistent with course policy.

- External resources and AI-assisted ideas/code should be acknowledged when used.
- During demonstration, all implementation choices must be explainable.
- The author must be able to justify model design, training decisions, and results.

---

## 8. Notes

- On Windows, quote paths containing spaces (for example, `Code/Part 3/...`).
- [Temp](Temp) contains drafts and intermediate files; final evidence should come from stable scripts and reports.
- For reproducibility, record key hyperparameters and random seeds when collecting final results.

---

## License

Educational use only for COMP3710 coursework.
