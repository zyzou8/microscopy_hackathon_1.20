export PYTHONPATH=/scratch/ypz5502/hackathon_1.20/pylibs
/storage/work/ypz5502/dinov3_gbsf/env/bin/python jobs/human_eval.py
for s in 1 2; do /storage/work/ypz5502/dinov3_gbsf/env/bin/python In2Se3_unet.py --plot --cpu --model N1000_clean10_low0_high90/seed$s; done
