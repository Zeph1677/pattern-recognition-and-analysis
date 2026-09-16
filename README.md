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
  - > 90% accuracy
    >
  - Demonstrable inference + one training epoch on Rangpur
  - Optional stretch: ~94% with mixed precision and strong training efficiency

Repository mapping:

- [Code/Part 3/Part3_1.py](<Code/Part%203/Part3_1.py>)
- [Code/Part 3/Part3_2.py](<Code/Part%203/Part3_2.py>)
- [Code/Part 3/Part3.md](<Code/Part%203/Part3.md>)

Current-source Rangpur result (job 592887, NVIDIA A100-PCIE-40GB): the
80-epoch, mixed-precision ResNet-18 used channels-last tensors and
`torch.compile`. Its startup provenance records the same SHA-256 as the local
`Part3_2.py` source (`fc1ff61cd578d462c7a225a6d597dccd104cab00dbff818d32e047e4104d38d4`).
The validation-selected checkpoint (epoch 80) obtained **94.16%** accuracy and
**0.2241** loss on the held-out 10,000-image CIFAR-10 test set. Training took
**331.1 s** and full-test inference took **2.7 s**, meeting the 94% / 360 s
challenge on that A100 configuration. The captured output is
[p3_592887_fast.out](Log/p3_job/p3_592887_fast.out). Retain the corresponding
Slurm `sacct` result and stderr record with the output when preparing the final
demonstration evidence.

Part 3.1 also has a retained 50-epoch LFW result: best validation accuracy
**91.24%** and held-out test accuracy **89.44%**, exceeding the Part 2 63.0%
baseline. Its checkpoint, JSONL metrics, and classification report are under
[`checkpoints/part3_1`](checkpoints/part3_1).

### Part 4 (up to 8 marks): Recognition

Requirement summary:

- 4.1: Git short course completion.
- 4.2/4.4: Recognition tasks with progressive difficulty:
  - Task 1 (VAE)
  - Task 2 (UNet, categorical segmentation, target DSC > 0.9 per label)
  - Task 3 (GAN, realistic brain generation)
- 4.5: Good GitHub practices, documentation quality, and code quality.

Repository mapping:

- [Code/Part 4/Part4_L1_VAE.py](<Code/Part%204/Part4_L1_VAE.py>)
- [Code/Part 4/Part4_L2_UNet.py](<Code/Part%204/Part4_L2_UNet.py>)
- [Code/Part 4/Part4_L3_GAN.py](<Code/Part%204/Part4_L3_GAN.py>)
- [Code/Part 4/Part4.ipynb](<Code/Part%204/Part4.ipynb>)
- [Code/Part 4/Part4.md](<Code/Part%204/Part4.md>)

Rangpur evidence is retained under [`Log/p4_job`](Log/p4_job). The repaired
VAE completed 50 epochs in job 593157 with a recorded test loss of **0.0094**.
It saved `vae_oasis_best.pt`, `loss_history.csv`, `reconstructions.png`, and
`latent_manifold.png` in the script-default remote output directory
`~/Temp/part4_vae/`; the local 10-epoch verification copy is archived under
`Log/p4_job/p4_local_vae_20260917/`. Job 593034 retained the full-test UNet
results and 100-epoch GAN results. The categorical UNet's held-out per-class
DSC values were **0.9993 / 0.9649 / 0.9644 / 0.9781**; foreground classes 1--3
each exceeded 0.9. The GAN archive contains fixed-noise samples, checkpoints,
and a loss curve. These records establish execution and quantitative UNet
performance; GAN realism and anatomical diversity still require visual
assessment of the saved samples. The Advanced Git short-course completion
record remains an external demonstration requirement and is not replaced by
repository commits.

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

## 4. Rangpur HPC Guide

The commands below use **Windows PowerShell** locally and **Bash** after
logging in to Rangpur. Replace `<zID>` with your UQ account ID. The hostname,
your home directory, queue availability, and job status are live
infrastructure details: verify them at the time of use rather than relying on
old job IDs or historical outputs.

### 4.1 Log in and prepare the project directory

Run this from PowerShell:

```powershell
ssh <zID>@rangpur.compute.eait.uq.edu.au
```

After the prompt changes to Rangpur, prepare the expected project layout and
confirm the Python environment:

```bash
mkdir -p ~/demo2/{Part3,Part4,data,checkpoints,Temp}
cd ~/demo2
source ~/miniconda3/bin/activate
conda activate torch
python --version
python -c "from sklearn.decomposition import PCA; print('scikit-learn: OK')"
```

`scikit-learn: OK` confirms that the Part 4 PCA dependency is available in the
active `torch` environment. The shared OASIS dataset is expected at
`/home/groups/comp3710/OASIS`; do not upload a duplicate unless course staff
instruct otherwise.

### 4.2 Upload source files and Slurm scripts

Exit Rangpur with `exit`, then run these commands from the repository root in
PowerShell. The quotes are required because the local directories contain
spaces.

```powershell
$uqHost = '<zID>@rangpur.compute.eait.uq.edu.au'

scp "Code/Part 3/Part3_2.py" "${uqHost}:~/demo2/Part3/"
scp "Code/Part 4/Part4_L1_VAE.py" "${uqHost}:~/demo2/Part4/"
scp "Code/Part 4/Part4_L2_UNet.py" "${uqHost}:~/demo2/Part4/"
scp "Code/Part 4/Part4_L3_GAN.py" "${uqHost}:~/demo2/Part4/"
scp "Log/p3_job/run_part3.slurm" "${uqHost}:~/demo2/"
scp "Log/p4_job/run_part4.slurm" "${uqHost}:~/demo2/"
```

The retained scripts are working examples, not a substitute for checking the
current course configuration. Inspect them on Rangpur before submission and
adjust only settings that are authorised for the current assessment:

```bash
cd ~/demo2
bash -n run_part3.slurm
bash -n run_part4.slurm
sed -n '1,220p' run_part3.slurm
sed -n '1,260p' run_part4.slurm
```

### 4.3 Submit and monitor jobs

Submit from `~/demo2` and retain the job ID printed by `sbatch`:

```bash
sbatch run_part3.slurm
sbatch run_part4.slurm
```

Monitor only your own jobs:

```bash
squeue -u "$USER"
sacct -j <job-id> --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
tail -n 60 p3_fast_<job-id>.out
tail -n 60 p4_<job-id>.out
```

For a live summary of your jobs, the running jobs in `comp3710`, the number of
running and pending jobs, and Slurm's estimated start times, use:

```bash
watch -n 10 '
echo "===== My jobs ====="
squeue --me

echo
echo "===== Running jobs in comp3710 ====="
squeue -p comp3710 -t R -o "%.18i %.12j %.10u %.2t %.10M %.3D %N"

echo
echo -n "Running comp3710 jobs: "
squeue -h -p comp3710 -t R | wc -l

echo -n "Pending comp3710 jobs: "
squeue -h -p comp3710 -t PD | wc -l

echo
echo "===== Estimated start times for my jobs ====="
squeue --start --me
'
```

This refreshes every 10 seconds; press `Ctrl+C` to stop it. `R` means running
and `PD` means pending. The counts are job counts rather than a guaranteed GPU
count, and estimated start times can change as the scheduler state changes.

`PD (Priority)` means the job is waiting for scheduler priority; it is not a
Python failure. `R` means running. Treat a run as completed only when `sacct`
reports `COMPLETED` with `ExitCode` `0:0`, the corresponding `.err` file is
empty or contains no traceback, and the final `.out` log records completion.
For a failure, inspect the matching error log and script before changing
resources or submitting another job:

```bash
cat p3_fast_<job-id>.err
cat p4_<job-id>.err
scontrol show job <job-id>
```

The Part 4 script runs VAE, UNet, and GAN sequentially. A VAE environment or
import error prevents the later stages from running. Do not cancel or duplicate
a queued job unless you intend to stop that exact job.

### 4.4 Download logs and generated artefacts

Exit to PowerShell before running `scp`. Download into a local directory that
is separate from the source tree when preserving demonstration evidence:

```powershell
$uqHost = '<zID>@rangpur.compute.eait.uq.edu.au'
$localEvidence = '.\\rangpur-download'
New-Item -ItemType Directory -Force $localEvidence | Out-Null

scp "${uqHost}:~/demo2/p3_fast_<job-id>.out" $localEvidence
scp "${uqHost}:~/demo2/p3_fast_<job-id>.err" $localEvidence
scp "${uqHost}:~/demo2/p4_<job-id>.out" $localEvidence
scp "${uqHost}:~/demo2/p4_<job-id>.err" $localEvidence
scp -r "${uqHost}:~/demo2/checkpoints" $localEvidence
scp -r "${uqHost}:~/demo2/Temp/<job-id>" $localEvidence
```

Confirm that the downloaded logs, checkpoints, metrics, and image outputs
match the recorded job ID before using them as demonstration evidence. Training
loss curves alone do not establish GAN realism; inspect the generated samples.

---

## 5. Dataset Notes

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

## 6. How To Run Locally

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

## 7. Demonstration Checklist (Aligned to Lab Sheet)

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

## 8. Academic Integrity and AI Usage

This project may use AI tools as learning assistants, consistent with course policy.

- External resources and AI-assisted ideas/code should be acknowledged when used.
- During demonstration, all implementation choices must be explainable.
- The author must be able to justify model design, training decisions, and results.

---

## 9. Notes

- On Windows, quote paths containing spaces (for example, `Code/Part 3/...`).
- [Temp](Temp) contains drafts and intermediate files; final evidence should come from stable scripts and reports.
- For reproducibility, record key hyperparameters and random seeds when collecting final results.

---

## License

Educational use only for COMP3710 coursework.
