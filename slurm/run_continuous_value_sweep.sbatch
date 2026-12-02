#!/bin/bash
#SBATCH --job-name=vlm-cv-sweep
#SBATCH --account=fc_keenan
#SBATCH --partition=savio3_gpu
#SBATCH --qos=a40_gpu3_normal
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=n0214.savio3
#SBATCH --time=05:00:00
#SBATCH --output=logs/continuous-value-sweep-%j.out
# Development sweep (docs/continuous-value-sweep-protocol.md): zoom, context, resolution, tick count x 3 prompts.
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
test -f scripts/continuous_value_sweep.py
test -f scripts/continuous_value_dev2.py
test -f experiments/continuous-value-sweep/manifest.json
nvidia-smi
python -u scripts/continuous_value_sweep.py run --output "runs/continuous-value-sweep-${SLURM_JOB_ID}"
