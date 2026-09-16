#!/bin/bash
# Full COMP3710 Part 3.2 A100 training run. Submit from ~/demo2 with:
#   sbatch Part3/run_part3_2_full.slurm
#SBATCH --job-name=part3-fast
#SBATCH --partition=comp3710
#SBATCH --account=comp3710
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00
#SBATCH --output=part3_fast_%j.out
#SBATCH --error=part3_fast_%j.err

set -euo pipefail

cd "$HOME/demo2"
source "$HOME/miniconda3/bin/activate"
conda activate torch

echo "Job: $SLURM_JOB_ID"
echo "Host: $(hostname)"
nvidia-smi --query-gpu=name --format=csv,noheader

python -u Part3/Part3_2.py \
  --mode train \
  --epochs 100 \
  --batch-size 1024 \
  --learning-rate 0.8 \
  --num-workers "$SLURM_CPUS_PER_TASK" \
  --data-dir "$PWD/data" \
  --output-dir "$PWD/checkpoints" \
  --validate-every 5 \
  --checkpoint-every 5 \
  --metrics-every 5 \
  --mixed-precision \
  --channels-last \
  --compile-model
