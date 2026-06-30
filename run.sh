#!/bin/bash
#SBATCH --job-name=xrl
#SBATCH --output=xrl%j.out
#SBATCH --error=xrl%j.err
#SBATCH --partition=longq
#SBATCH --qos=longq
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=40000M
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00

module load anaconda/2023.03-1
eval "$(conda shell.bash hook)"
conda activate pytorch_gpu1

nvidia-smi

python -u run_experiment_std.py --episodes 10000 --seeds 2