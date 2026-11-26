#!/bin/bash
#SBATCH --job-name=part3-demo
#SBATCH --partition=comp3710
#SBATCH --account=comp3710
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=part3_demo_%j.out
#SBATCH --error=part3_demo_%j.err

set -euo pipefail

cd "$HOME/demo2"

source "$HOME/miniconda3/bin/activate"
conda activate torch

echo "Job: $SLURM_JOB_ID"
echo "Host: $(hostname)"
#nvidia-smi

python -u Part3/Part3_2.py \
  --mode rangpur-demo \
  --mixed-precision \
  --num-workers "$SLURM_CPUS_PER_TASK" \
  --data-dir "$PWD/data" \
  --output-dir "$PWD/Temp/p3_demo_$SLURM_JOB_ID"
