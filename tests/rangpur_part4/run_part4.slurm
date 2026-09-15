#!/bin/bash
# COMP3710 Lab Demonstration 2 — Part 4 (VAE, categorical UNet, GAN)
# Each task is deliberately run in sequence on one A100 allocation so that its
# outputs and failures remain in one auditable Slurm log.
#SBATCH --job-name=part4-full
#SBATCH --partition=comp3710
#SBATCH --account=comp3710
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
# Rangpur's comp3710 QoS permits a maximum wall time of 12 hours per job.
#SBATCH --time=12:00:00
#SBATCH --output=part4_%j.out
#SBATCH --error=part4_%j.err

set -euo pipefail

readonly PROJECT_DIR="$HOME/demo2"
readonly DATA_ROOT="/home/groups/comp3710/OASIS"
readonly OUTPUT_ROOT="$PROJECT_DIR/Temp"

cd "$PROJECT_DIR"
source "$HOME/miniconda3/bin/activate"
conda activate torch

echo "Job: ${SLURM_JOB_ID}"
echo "Host: $(hostname)"
echo "Started: $(date --iso-8601=seconds)"
echo "Python: $(command -v python)"
nvidia-smi

mkdir -p "$OUTPUT_ROOT/part4_vae" "$OUTPUT_ROOT/part4_unet" "$OUTPUT_ROOT/part4_gan"

python -u "Part4/Part4_L1_VAE.py" \
  --data-root "$DATA_ROOT" \
  --epochs 50 \
  --batch-size 32 \
  --max-samples 9664 \
  --output-dir "$OUTPUT_ROOT/part4_vae"

python -u "Part4/Part4_L2_UNet.py" \
  --data-root "$DATA_ROOT" \
  --epochs 80 \
  --batch-size 16 \
  --mixed-precision \
  --checkpoint "$OUTPUT_ROOT/part4_unet/best.pt" \
  --output-dir "$OUTPUT_ROOT/part4_unet"

python -u "Part4/Part4_L3_GAN.py" \
  --data-root "$DATA_ROOT" \
  --epochs 100 \
  --batch-size 32 \
  --max-samples 9664 \
  --sample-every 5 \
  --checkpoint-dir "$OUTPUT_ROOT/part4_gan"

echo "Completed: $(date --iso-8601=seconds)"
