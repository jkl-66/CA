#!/bin/bash
#SBATCH --job-name=panc_unet_fold0
#SBATCH --partition=gpua800
#SBATCH --account=guangyuren_comp
#SBATCH --qos=2a800
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:a800:2
#SBATCH --mem=150G
#SBATCH -t 7-00:00:00
#SBATCH -o logs/panc_unet_fold0_%j.out
#SBATCH -e logs/panc_unet_fold0_%j.err
#SBATCH --mail-type=NONE

# ================================================================
# SBATCH submit script: synt.pancreas.fold0.no_pretrain.unet
# Partition: gpu4090 (RTX 4090, 2 GPUs allocated, 1 used)
# Data:      Pixel2Cancer/data/
# ================================================================

set -e

echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "Working dir: $(pwd)"

# Load modules
module load cuda
module load gcc/13.1.0-gcc-8.5.0-odd3sqo

# Run training script
bash train_pancreas_unet_fold0.sh

echo "Job finished at: $(date)"
