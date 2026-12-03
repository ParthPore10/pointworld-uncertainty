#!/bin/bash

#SBATCH --job-name=pw-finetune
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm_logs/%x_%j.out
#SBATCH --error=outputs/slurm_logs/%x_%j.err

set -euo pipefail

cd "$HOME/work/pointworld-uncertainty"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

PYTHON="$HOME/work/envs/pointworld/bin/python"

nvidia-smi

"$PYTHON" \
    "$HOME/work/pointworld-uncertainty/finetuning/train.py" \
    --epochs 10 \
    --batch-size 4 \
    --num-workers 4 \
    --lr 1e-5 \
    --precision bf16 \
    --patience 3 \
    --preprocessing-verified