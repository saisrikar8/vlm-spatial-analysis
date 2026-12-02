#!/bin/bash
#SBATCH --job-name=vlm-component-analysis
#SBATCH --account=fc_keenan
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/component-analysis-%j.out
#SBATCH --error=logs/component-analysis-%j.err
set -euo pipefail
module load python/3.11.6-gcc-11.4.0
cd /global/scratch/users/tummalasaisrikar/vlm-spatial-analysis/submissions/components-9c0dae55c8c4
source /global/scratch/users/tummalasaisrikar/vlm-spatial-analysis/.venv/bin/activate
mkdir -p analysis
sacct -X -j 40743850 --format=JobID,State,ExitCode,Elapsed -P > analysis/gpu-job-states-40743850.csv
python scripts/component_diagnostics.py --evaluate runs/components-40743850 \
  --output analysis/full-40743850 --baseline analysis/hpc-component-v1/baseline/interval_answers.csv
cat analysis/full-40743850/evaluation.json
cat analysis/full-40743850/diagnostic_summary.csv
