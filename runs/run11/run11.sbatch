#!/bin/bash -l
# run11: run9 again with collision-free scenes. Full position-vs-task run. 10 scenes x 9 positions x 3 instructions = 270
# model runs, then the per-layer analysis. Plots are drawn separately, after
# position_vs_task/predictions.md is filled in.
#
#   cd /fs/ess/PAS2324/alinaliu.12278/VLAinterp && sbatch runs/run11/run11.sbatch
#
#SBATCH --account=PAS2324
#SBATCH --job-name=vla_run11
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:v100-32g:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH -o /fs/ess/PAS2324/alinaliu.12278/VLAinterp/runs/run11/run11_%j.log
cd /fs/ess/PAS2324/alinaliu.12278/VLAinterp
source /fs/ess/PAS2324/alinaliu.12278/VLAinterp/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
git log --oneline -1
date
python position_vs_task/make_images.py --out_dir runs/run11 &&
python position_vs_task/run_model.py --out_dir runs/run11 &&
python position_vs_task/analyze.py --out_dir runs/run11 --workers 8
status=$?
date
echo "[job] python exit code ${status}"
exit ${status}
