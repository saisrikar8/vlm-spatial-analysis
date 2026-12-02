#!/bin/bash
#SBATCH --job-name=vlm-structured-analysis
#SBATCH --account=fc_keenan
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/structured-analysis-%j.out
#SBATCH --error=logs/structured-analysis-%j.err
set -euo pipefail
module load python/3.11.6-gcc-11.4.0
cd /global/scratch/users/tummalasaisrikar/vlm-spatial-analysis/submissions/structured-f32f12415de6
source /global/scratch/users/tummalasaisrikar/vlm-spatial-analysis/.venv/bin/activate
mkdir -p analysis
sacct -X -j 40767716 --format=JobID,State,ExitCode,Elapsed -P > analysis/gpu-job-states-40767716.csv
python scripts/structured_prototype.py --evaluate runs/structured-40767716 \
  --output analysis/full-40767716 \
  --image-baseline analysis/hpc-structured-v1/baseline/image_answers.csv \
  --text-baseline analysis/hpc-structured-v1/baseline/text_answers.csv
cat analysis/full-40767716/evaluation.json
cat analysis/full-40767716/summary.csv
