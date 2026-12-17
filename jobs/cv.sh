#!/bin/bash
#SBATCH -A nua10_cr_default
#SBATCH -p standard
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 02:00:00
#SBATCH -J in2se3_cv
#SBATCH --array=0-4
#SBATCH -o /scratch/ypz5502/hackathon_1.20/logs/cv_fold%a_%A.log
set -e
cd /scratch/ypz5502/hackathon_1.20
export PYTHONPATH=/scratch/ypz5502/hackathon_1.20/pylibs
PY=/storage/work/ypz5502/dinov3_gbsf/env/bin/python
nvidia-smi -L
# 5-fold CV, 8:2 train(+val):test per fold, original hyperparameters, seed 1; each fold evaluates on its own held-out fold
$PY In2Se3_unet.py --train --seed 1 --fold $SLURM_ARRAY_TASK_ID --n-folds 5
