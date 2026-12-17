#!/bin/bash
#SBATCH -A nua10_cr_default
#SBATCH -p standard
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -J in2se3_smoke
#SBATCH -o /scratch/ypz5502/hackathon_1.20/logs/smoke_%j.log
cd /scratch/ypz5502/hackathon_1.20
export PYTHONPATH=/scratch/ypz5502/hackathon_1.20/pylibs
PY=/storage/work/ypz5502/dinov3_gbsf/env/bin/python
nvidia-smi -L
$PY In2Se3_unet.py --check
$PY In2Se3_unet.py --train --seed 1 --max-steps 300 --tag smoke
$PY In2Se3_unet.py --plot --model N1000_clean10_low0_high90__smoke/seed1
