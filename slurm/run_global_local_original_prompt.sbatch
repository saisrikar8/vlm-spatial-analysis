#!/bin/bash
#SBATCH --job-name=vlm-original-prompt
#SBATCH --account=fc_keenan
#SBATCH --partition=savio3_gpu
#SBATCH --qos=a40_gpu3_normal
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=n0214.savio3
#SBATCH --time=03:00:00
#SBATCH --output=logs/original-prompt-%j.out
set -euo pipefail
PROJECT_ROOT=/global/scratch/users/tummalasaisrikar/vlm-spatial-analysis
cd "${VLM_EXPERIMENT_ROOT:?Set frozen snapshot}"
module load python/3.11.6-gcc-11.4.0
source "$PROJECT_ROOT/.venv/bin/activate"
export PYTHONPATH="$PROJECT_ROOT/submissions/sft-peft0171:${PYTHONPATH:-}"
export HF_HOME="$PROJECT_ROOT/hf-cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
nvidia-smi
python -u scripts/global_local_original_prompt.py run --adapter-root "$PROJECT_ROOT/submissions/adapter-sites-dc6f0ae7f0f0/runs/adapter-sites-41037688/full-joint" --output "runs/global-local-original-prompt-${SLURM_JOB_ID}"
