#!/bin/bash
# COMP3710 Demonstration 2, Part 4: VAE, categorical UNet, and 2D GAN.
#SBATCH --job-name=part4-full
#SBATCH --partition=comp3710
#SBATCH --account=comp3710
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=part4_%j.out
#SBATCH --error=part4_%j.err

set -euo pipefail

readonly PROJECT_DIR="$HOME/demo2"
readonly DATA_ROOT="/home/groups/comp3710/OASIS"
readonly OUTPUT_ROOT="$PROJECT_DIR/Temp/part4_${SLURM_JOB_ID}"

cd "$PROJECT_DIR"
source "$HOME/miniconda3/bin/activate"
conda activate torch

echo "Job: ${SLURM_JOB_ID}"
echo "Host: $(hostname)"
echo "Started: $(date --iso-8601=seconds)"
echo "Python: $(command -v python)"
nvidia-smi

mkdir -p "$OUTPUT_ROOT/vae" "$OUTPUT_ROOT/unet" "$OUTPUT_ROOT/gan"

python -u "Part4/Part4_L1_VAE.py" \
  --data-root "$DATA_ROOT" \
  --epochs 50 \
  --batch-size 32 \
  --max-samples 9664 \
  --num-workers 4 \
  --mixed-precision \
  --output-dir "$OUTPUT_ROOT/vae"

python -u "Part4/Part4_L2_UNet.py" \
  --data-root "$DATA_ROOT" \
  --epochs 80 \
  --batch-size 16 \
  --mixed-precision \
  --checkpoint "$OUTPUT_ROOT/unet/best.pt" \
  --output-dir "$OUTPUT_ROOT/unet"

# No --test-limit: use the complete test set. GAN saves a resumable checkpoint
# and fixed-noise image after every epoch.
python -u "Part4/Part4_L3_GAN.py" \
  --data-root "$DATA_ROOT" \
  --epochs 100 \
  --batch-size 32 \
  --max-samples 9664 \
  --checkpoint-dir "$OUTPUT_ROOT/gan"

echo "Completed: $(date --iso-8601=seconds)"
