#!/bin/bash
#SBATCH -A nua10_cr_default
#SBATCH -p standard
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 02:00:00
#SBATCH -J in2se3_hold50
#SBATCH --array=1-2
#SBATCH -o /scratch/ypz5502/hackathon_1.20/logs/hold50_seed%a_%A.log
set -e
cd /scratch/ypz5502/hackathon_1.20
export PYTHONPATH=/scratch/ypz5502/hackathon_1.20/pylibs
PY=/storage/work/ypz5502/dinov3_gbsf/env/bin/python
nvidia-smi -L
# train on 10-40 nm, test on all 50 nm images; original hyperparameters; array index = seed
$PY In2Se3_unet.py --train --seed $SLURM_ARRAY_TASK_ID --test-thickness 50
