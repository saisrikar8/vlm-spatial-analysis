#!/bin/bash
#SBATCH --job-name=vlm-factors
#SBATCH --account=fc_keenan
#SBATCH --partition=savio3_gpu
#SBATCH --qos=a40_gpu3_normal
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=n0214.savio3
#SBATCH --time=03:00:00
#SBATCH --output=logs/presentation-factors-%j.out
set -euo pipefail
PROJECT_ROOT=/global/scratch/users/tummalasaisrikar/vlm-spatial-analysis
cd "${VLM_EXPERIMENT_ROOT:?Set frozen snapshot}"
test -f scripts/presentation_factors.py
test -f experiments/presentation-factors-v1/manifest.json
module load python/3.11.6-gcc-11.4.0
source "$PROJECT_ROOT/.venv/bin/activate"
export HF_HOME="$PROJECT_ROOT/hf-cache"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
echo "GPU preflight on $(hostname)"
nvidia-smi
python -u - <<'CHECK'
import os, torch
print('CUDA_VISIBLE_DEVICES:', os.environ.get('CUDA_VISIBLE_DEVICES'), flush=True)
print('torch:', torch.__version__, 'CUDA build:', torch.version.cuda, flush=True)
assert torch.cuda.is_available(), 'CUDA unavailable before model loading'
assert torch.cuda.is_bf16_supported(), 'BF16 unsupported'
x=torch.ones(1,device='cuda'); torch.cuda.synchronize()
print('GPU verified:', torch.cuda.get_device_name(0), x.item(), flush=True)
CHECK
python -u scripts/presentation_factors.py run --dataset experiments/presentation-factors-v1 --output "runs/presentation-factors-${SLURM_JOB_ID}"
