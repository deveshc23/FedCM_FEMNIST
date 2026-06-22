#!/bin/bash
#SBATCH --job-name=fedcm_experiments
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=32:00:00
#SBATCH --output=fedcm_experiments.log

source ~/.bashrc
conda activate fedavg

cd ~/FedCM

# 1. Run the complete experimental pipeline for all 4 baselines and FEMNIST
python run_experiments.py

# 2. Generate the summary plots from the results directory
python visualize.py
