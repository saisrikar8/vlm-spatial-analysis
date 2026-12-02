#!/bin/bash
#SBATCH --job-name=vlm-cv-filled
#SBATCH --account=fc_keenan
#SBATCH --partition=savio3_gpu
#SBATCH --qos=a40_gpu3_normal
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=n0214.savio3
#SBATCH --time=02:00:00
#SBATCH --output=logs/continuous-value-filled-%j.out
# Filled marker on dev2 points (docs/continuous-value-filled-protocol.md). Development only.
set -euo pipefail
PROJECT_ROOT=/global/scratch/users/tummalasaisrikar/vlm-spatial-analysis
cd "${VLM_EXPERIMENT_ROOT:?Set frozen snapshot}"
module load python/3.11.6-gcc-11.4.0
source "$PROJECT_ROOT/.venv/bin/activate"
export HF_HOME="$PROJECT_ROOT/hf-cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
test -f scripts/continuous_value_filled.py
test -f scripts/continuous_value_dev2.py
test -f experiments/continuous-value-filled/manifest.json
test -f experiments/continuous-value-dev2/manifest.json
nvidia-smi
python -u scripts/continuous_value_filled.py run --output "runs/continuous-value-filled-${SLURM_JOB_ID}"
