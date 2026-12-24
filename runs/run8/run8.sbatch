#!/bin/bash -l
# run8: small run of the position-vs-task experiment. 1 scene x 9 positions x 3
# instructions = 27 model runs. For checking images, prompts and slots only.
# Needs the openvla-7b-finetuned-libero-goal checkpoint in hf_cache.
#
#   cd /fs/ess/PAS2324/alinaliu.12278/VLAinterp && sbatch runs/run8/run8.sbatch
#
#SBATCH --account=PAS2324
#SBATCH --job-name=vla_run8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:v100-32g:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -o /fs/ess/PAS2324/alinaliu.12278/VLAinterp/runs/run8/run8_%j.log
cd /fs/ess/PAS2324/alinaliu.12278/VLAinterp
source /fs/ess/PAS2324/alinaliu.12278/VLAinterp/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
git log --oneline -1
date
python position_vs_task/test_analyze.py &&
python position_vs_task/make_images.py --out_dir runs/run8 --scenes 0 &&
python position_vs_task/run_model.py --out_dir runs/run8
status=$?
date
echo "[job] python exit code ${status}"
exit ${status}
