#!/bin/bash
#SBATCH -A nua10_cr_default
#SBATCH -p standard
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 04:00:00
#SBATCH -J in2se3_all
#SBATCH -o /scratch/ypz5502/hackathon_1.20/logs/all_%j.log
set -e
cd /scratch/ypz5502/hackathon_1.20
export PYTHONPATH=/scratch/ypz5502/hackathon_1.20/pylibs
PY=/storage/work/ypz5502/dinov3_gbsf/env/bin/python
S="$PY In2Se3_unet.py"
D=N1000_clean10_low0_high90
nvidia-smi -L
$S --check
$S --train --seed 1 --max-steps 300 --tag smoke
$S --train --seed 1
$S --train --seed 2
$S --eval-all
$S --summary
$S --plot --model $D/seed1
$S --plot --model $D/seed2
