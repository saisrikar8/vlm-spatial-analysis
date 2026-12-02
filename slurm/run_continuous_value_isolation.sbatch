#!/bin/bash
#SBATCH --job-name=vlm-cv-isolation
#SBATCH --account=fc_keenan
#SBATCH --partition=savio3_gpu
#SBATCH --qos=a40_gpu3_normal
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=n0214.savio3
#SBATCH --time=04:30:00
#SBATCH --output=logs/continuous-value-isolation-%j.out
# Isolation test (docs/continuous-value-isolation-protocol.md): rings x target size x map x prompt on dev2 points.
set -euo pipefail
PROJECT_ROOT=/global/scratch/users/tummalasaisrikar/vlm-spatial-analysis
cd "${VLM_EXPERIMENT_ROOT:?Set snapshot}"
module load python/3.11.6-gcc-11.4.0
source "$PROJECT_ROOT/.venv/bin/activate"
export HF_HOME="$PROJECT_ROOT/hf-cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
test -f scripts/continuous_value_isolation.py
test -f experiments/continuous-value-isolation/manifest.json
nvidia-smi
python -u scripts/continuous_value_isolation.py run --output "runs/continuous-value-isolation-${SLURM_JOB_ID}"
