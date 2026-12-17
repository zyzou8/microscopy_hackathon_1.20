#!/bin/bash
#SBATCH -A nua10_cr_default
#SBATCH -p standard
#SBATCH -c 1
#SBATCH --mem=6G
#SBATCH -t 02:00:00
#SBATCH -J atomap
#SBATCH --array=0-39
#SBATCH -o /scratch/ypz5502/hackathon_1.20/logs/atomap_%x_%A_%a.log
# usage: sbatch --export=MODE=own jobs/atomap.sh   (or MODE=oracle); then: python atomap_eval.py --mode $MODE --merge
set -e
cd /scratch/ypz5502/hackathon_1.20
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/storage/work/ypz5502/envs/atomap/bin/python atomap_eval.py --mode "$MODE" --shard "$SLURM_ARRAY_TASK_ID" --n-shards 40
