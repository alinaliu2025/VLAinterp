#!/bin/bash -l
# run10: position-vs-task rollouts. 9 positions x 3 tasks x 3 scenes = 81 robot
# attempts, up to 300 steps each. Only after the main figure from run11 has been
# discussed. Resumable: resubmitting skips finished attempts.
#
#   cd /fs/ess/PAS2324/alinaliu.12278/VLAinterp && sbatch runs/run10/run10.sbatch
#
#SBATCH --account=PAS2324
#SBATCH --job-name=vla_run10
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:v100-32g:1
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH -o /fs/ess/PAS2324/alinaliu.12278/VLAinterp/runs/run10/run10_%j.log
cd /fs/ess/PAS2324/alinaliu.12278/VLAinterp
source /fs/ess/PAS2324/alinaliu.12278/VLAinterp/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
git log --oneline -1
date
python position_vs_task/rollouts.py --out_dir runs/run10 --save_video
status=$?
date
echo "[job] python exit code ${status}"
exit ${status}
